# NemoChonk 95B IQ2_XXS on free Colab T4 (chonk.cpp) — GREEN 2026-12-20

Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview (95.2B total / 6.7B active MoE)
at uniform IQ2_XXS (28.21 GB GGUF, Xylolabs) via prebuilt chonk.cpp v1.2.0
(sm_75 cubins included) with mmap expert streaming. Manual VM-side route:
upload `{setup,serve,gen}.py` to `/content`, run setup, then serve (detached),
then gen. Server: `127.0.0.1:18080/completion`, raw `[INST]...[/INST]` prompts.

## Verified numbers (T4 15,360 MiB sm_75, RAM 12,975 MiB, ctx 4096)

- Load 28.1 s; MoE cache 7,421 MiB vs 23,184 MiB host expert store (32.0%);
  model trunk 3,701 MiB; peak VRAM ~13,511 MiB; zero server crashes in 32-item battery.
- Bench temp 0, prompt-cache off, median of 3 (strong warming trend):
  short (20 in / 256 out) decode **11.09 tok/s** (4.68→11.09→23.05);
  long (3,551 in / 128 out) decode **14.18 tok/s** (7.25→14.18→16.86),
  prefill **137 tok/s** median.
- Battery fresh items exact-graded: math 7/7, EN 6/6, 繁中 5/7, Cantonese 4/4,
  code 4/6 exec-verified, needle 1/1, determinism 1/1 = **28/32, 0 crashes**.
  Caveats: THINK-phase repetition loops occur (answers still extractable);
  code fails were THINK truncation at cap, not wrong code; one 繁中 factual
  error (唐朝開國皇帝 answered 李世民).

## Tier ladder on free T4 (same runtime/flags/workloads)

| Tier | Size | Decode short/long | Quality | Stability |
|---|---|---|---|---|
| IQ1_S | 21.5 GB | 26.87 / 27.52 | RED (繁中/code loops) | stable |
| **IQ2_XXS** | **28.2 GB** | **11.09 / 14.18** | **28/32** | **stable, 0 crashes** |
| DMix-Q2_K | 30.3 GB | 7.50 / 6.84 | perfect on completed | **crashes 12/32 — GFNI SIGILL, see pitfalls** |
| IQ3_XXS | 40.6 GB | 3.64 / 2.66 | 31/32 | stable, disk-bound |

IQ2_XXS is the sweet spot: uniform quant avoids the DMix mixed-tensor crash,
cache fraction 32% keeps it off the SSD cliff IQ3 hits (~136 MB/token reads).

## Pitfalls

- `-cmoe -lm mmap --moe-cache-fit -fitt 1536` mandatory; `-lm none` OOMs RAM.
- `LD_LIBRARY_PATH` must include `/usr/lib64-nvidia` (libcuda) + binary dir.
- Raw `[INST]...[/INST]` only; embedded chat template echo-loops.
- Budget ≥512 tokens; THINK eats small budgets.
- MTP draft hurts under disk-streaming (measured on IQ3: 1.6–2.1 vs 3.64 tok/s).
- Cold first run is ~3–5× slower than warm; report medians with warming noted.
- Port 8080 may be bound on Colab; recipe uses 18080.
- GFNI SIGILL: prebuilt `libggml-cpu.so` emits GFNI in the IQ2_XS tiled
  kernel with no runtime guard; Colab Xeons lack GFNI, so GGUFs with IQ2_XS
  experts (DMix-Q2_K) crash deterministically in server prefill. Uniform
  IQ2_XXS (this recipe) never hits that kernel. Native-rebuilt
  `libggml-cpu.so` swap fixes DMix (12/12). Filed: V3sr/chonk.cpp#6.
- BF16 is a 13× trap on T4 (1.68 vs 22.3 TFLOPS FP16); cast BF16→FP16 in
  any torch-side work around this recipe.

## Cold start (playbook setup.py, fresh-box re-run 2026-12-20)

setup.py downloads weights via 4 parallel HTTP Range streams (no fsync in
path) while the chonk tarball downloads/extracts/verifies concurrently;
SHA256 verify is a hard gate before setup exits. Measured end-to-end on a
fresh free T4 exactly as documented (setup → serve → gen → bench):

- Weights download **164.6 s at 171 MB/s** (4 streams) vs 275.7 s
  single-stream baseline (1.67×); chonk prep 102.9 s fully overlapped.
- SHA256 verify 167.4 s (disk-bound after page-cache eviction; Colab Xeon
  has no SHA-NI) — now the largest cold-start tax.
- **Setup total 332.0 s**; serve healthy in 30.2 s; gen correct
  (玉山 3,952公尺, 14.70 tok/s decode).
- Bench spot check: short decode median **16.26 tok/s** (6.08→16.26→22.48),
  long **14.00 tok/s** (7.39→14.00→19.79), long prefill 119 tok/s —
  in band vs the GREEN baseline above. Battery spot 6: math/EN/needle
  exact, 繁中 correct inside THINK loop, Cantonese loop, code THINK
  truncation (known caveats, zero crashes).

Licence: Mistral 5 Ecosystem Open-Weight (modified MIT; MaaS / >$1B revenue
needs separate agreement). chonk.cpp MIT. Weights SHA256
`cfb621ba428fe2c7cb8ebe378ad8c11832eaeb579208e3a286180de16060bc2f` (HF LFS-matched).
Wrapper re-run end-to-end on a fresh box 2026-12-20 (numbers above).
