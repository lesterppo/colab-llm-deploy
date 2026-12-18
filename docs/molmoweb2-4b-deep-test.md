# MolmoWeb2-4B deep test — Colab T4, 2026-12-18

**Verdict: GREEN.** `allenai/molmoweb2_4B` @ `d2fd3bf1` (Ai2 visual web
agent, Qwen3.5-4B full fine-tune incl. vision encoder, Apache 2.0) loads
and grounds accurately on a free T4. Account kyu008008, no fallback.
Recipe: [vision/molmoweb2-4b/](../vision/molmoweb2-4b/README.md) (manual
batch worker, not served, not wired into deploy.py).

## Route

transformers 5.8.1, `AutoModelForImageTextToText`, FP16, sdpa, batch 1,
greedy (vendor eval temp 0.7 — deviation). flash-linear-attention /
causal-conv1d uninstalled proactively (fla kernel exceeds T4 64KB shared
memory; torch fallback, no kernel failure seen). Format per model card:
system prompt literally `molmoweb`, user = 1280x720 screenshot +
`\nOn <url>: <task>`, reply = thought + `<tool_call>` computer_use action,
coordinates 0-1000; history keeps newest screenshot only.

T4 evidence: Tesla T4, 15,360 MiB, cc 7.5. Load 290s incl. 9.1GB
download (38s cached). VRAM 9,053 MiB after load; torch peak alloc
13,396 MiB; 14,563 MiB after the 20k-ctx probe. ~920 input tokens per
screenshot turn. Latency/action median 4.8s, mean 5.7s, max 13.1s,
first call 16.8s warmup.

## Scores (own synthetic PIL UIs, known boxes)

- Live: "find wireless headphones, add to cart" -> `left_click
  [139.8,719.4]`, correct button.
- Grounding **32/32 parse, 32/32 in-box**: en 25/25, identical
  "Download"-button distractors 2/2 (correct row), ambiguous
  dual-Subscribe 1/1, Chinese instructions on English UI 4/4. Mean
  normalized distance to box center 0.0031, max 0.0079 — dead-center.
- Multi-step trace **4/5**: search box, Search, **Search again (miss)**,
  Checkout, terminate with summary. The results screenshot was identical
  to the homepage in the synthetic render; the model reasoned "search
  seems to have not navigated" and repeated the action — a repeat-action
  loop tendency on unchanged pages. Any agent loop needs a guard.
- Ctx probes (padded history): 9,808 input tokens -> 15.5s, hit;
  20,238 tokens -> 29.2s, hit, but CUDA allocator OOM warnings/retries
  at the VRAM ceiling. Practical T4 cap ≤16k total input.

## Weak spots / gaps

Synthetic UIs are far cleaner than real sites — 32/32 will not transfer
literally; no live-website browsing tested. Chinese tested as instruction
only, not CJK UI. vLLM `--dtype half` untested (likely faster than
4.8s/action). First battery run crashed at task 19/32 on a bug in the
test scene script; fixed and resumed, merged record is the evidence.

Vendor numbers (labelled, not ours): family avg benchmark 4B 60.3 vs
2B 38.6 across five web-agent benchmarks (Ai2 model cards).
