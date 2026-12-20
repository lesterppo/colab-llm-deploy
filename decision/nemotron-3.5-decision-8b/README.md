# Nemotron 3.5 Decision 8B — GGUF decision worker (manual VM-side)

NVIDIA Nemotron 3.5 Decision 8B (8.49B, OpenMDW 1.1) via community
GGUF `Me-Daniel/Nemotron-3.5-Decision-8B-GGUF` 7.0G DMix Q6_K
(6,970,656,192 B; community quantization, not an NVIDIA release).
Official BF16 ~17 GB and NVFP4 (Blackwell-only) do NOT fit T4 — the
GGUF + llama.cpp `/v1/systemone` route is the T4 route. **GREEN on
free T4 2026-12-20.** Not wired into deploy.py (not an OpenAI-chat
API). Deep test: [docs/nemotron-3.5-decision-deep-test.md](../../docs/nemotron-3.5-decision-deep-test.md).

## Run it (Colab T4 session, upload the 3 scripts, exec_detach each)

```bash
python3 /content/setup.py   # llama.cpp b13335 prebuilt CUDA + GGUF
python3 /content/serve.py   # llama-server 127.0.0.1:18080, health+VRAM gated
python3 /content/gen.py     # example, or /content/gen_config.json
```

## Load-bearing rules

- llama.cpp **b13335 official Ubuntu CUDA 12.8 prebuilt** + cudart
  tarball; source build on the 2-CPU VM was abandoned (build time +
  session reclaim). `-ngl 99 -fa on -c 8192 -b 8192 -ub 8192
  --parallel 1`; flash-attn ON works on sm_75 for this arch.
  `LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
  or silent CPU fallback (pitfall 16); serve.py hard-fails VRAM <1 GB.
- Batch = context: each decision read is one prefill pass, so
  `-b`/`-ub` must equal `-c`. 16k reads: restart `CTX=16384`
  (peak 13,027 MiB measured).
- **Score type is weak + overconfident** (pitfall 29): exact-level
  61.3%, ECE 0.297, mean conf 0.852; within-1 96.8%. Use expected
  score, recalibrate per task. NVIDIA's "confidence is not
  calibrated" warning confirmed for score, not noul/choice
  (ECE 0.004/0.019 on our battery).
- Multi-question (shared-state) requests give no speedup
  (1.88 s vs 1.93 s separate, agreement 1.0) — send separately.

## Measured (2026-12-20, free T4, own labelled batteries)

Load 111.1 s, VRAM 9,489 MiB loaded @8k / 9,581 after tests,
latency p50 0.195 s/decision. Phase 1 n=122: noul 44/44, choice
47/47, score 19/31 exact. aiXdecision 90-item battery reused
verbatim: 87.8% vs aiXdecision-4B recorded 86.7%, p50 0.195 vs
0.234 s, ECE worse (0.086 vs 0.048, score-driven). Extensive round
total 223 graded, phase-2 n=101 acc 91.1%. Chinese predicate/choice
perfect on small n. Abstention mixed (no-evidence p 0.009–0.626).
Untested: 128k ctx (16k needle only), BF16 parity of the community
quant, fine-tuning route. Wrapper scripts adapted from the proven
VM drivers, **not re-run as a wrapper on a fresh VM**.
