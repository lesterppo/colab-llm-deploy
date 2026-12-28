# tstt workflow → optimizing our other model deployments

Source: spelabs-ai/tstt @25a4f66 (deep test 2026-12-28, [tstt-deep-test.md](tstt-deep-test.md)).
Each item: what tstt does → what we change in colab-llm-deploy / local recipes.
Landed 2026-12-28 with the asr/tstt recipe.

## 1. Load-time work audit → move it into the artifact
tstt folds LayerNorm/BatchNorm/macaron 0.5/1√d_k/xscale into adjacent linears at
conversion (exact in fp32), fuses Cohere encoder-bridge into decoder cross-KV
(−2.9M params, −1 GEMM/clip), ties embeddings, precomputes int8 row sums into the
file (load 45 ms → 1.8 ms measured; +0.6% size, old engines ignore the extra tensors).
Our change: every recipe gets a "load audit" line — what is computed/dequantized/
repacked at load, its seconds, and whether a converted artifact can carry it instead
(GGUF repack, pre-quantized KV scales, tokenizer merges). The one miss we found
(release Accurate shipped without row sums) is the cautionary tale: the optimized
artifact must be the shipped artifact, verified by hash.

## 2. Bit-identical gate for speed changes
CONTRIBUTING rule: kernel/model speed-ups keep transcripts bit-identical at any thread
count (`--dump` every activation, compare), or the PR shows WER before/after.
Exact integer GEMMs make this possible; float-around-GEMM drift is named, not hidden.
Our change: per recipe, a golden-output file (fixed prompts/clips → output hash) in the
recipe folder; any engine/flag/quant change re-runs it and reports identical vs
score-delta. Thread/batch invariance is part of the gate (we already exact-grade
batteries; add the hash so "same score, different text" cannot slip through).

## 3. Independent reference parity, layer by layer
`ref/` is a plain-PyTorch reimplementation loading checkpoints strict=True;
`tools/parity.py` compares C vs reference per layer. fp32 transcripts identical to
NeMo on 5,559/5,559 utts; int8 delta then measured separately (178/200 same text).
Our change: for converted/quantized recipes, separate (a) conversion parity
(f32/fp16 artifact vs upstream, exact or bounded) from (b) quant delta (score on
fixed set). We often report only (b); (a) is what catches silent converter bugs.

## 4. Bench methodology as a shipped artifact
docs/BENCHMARKS.md: same checkpoint across engines, median of 3, round-robin order,
warm cache stated, load excluded but cold cost disclosed, earlier-pass rows flagged,
caveats section (one CPU, WSL2, read speech), `tools/bench.py` reproduce commands,
results JSON keyed by command line. Our change: recipe deep-test docs adopt the same
skeleton — median-of-3 for headline speed, cold vs warm load split, "measured in an
earlier pass" flags when comparing across days/accounts, one reproduce command.

## 5. Quant choice by resident memory, not file size
Cohere q4 file is 257 MB vs q8 446 MB, but unpacks to ~459 MB private heap while
mmap'd q8 dirty RAM is ~13–23 MiB; grouped-q4 is slower AND bigger resident — kept
only for A/B. Browser flips the answer (no mmap → q4 wins on download).
Our change: catalog rows state peak private/dirty (or VRAM + host RAM) beside file
size for every quant tier, and the surface that flips the choice (Colab T4 vs local
CPU vs phone). Already partly done (PLE lazy mmap); make dirty-vs-clean explicit —
RSS including mmap pages overstates private cost by ~10–20× here.

## 6. Format: aligned mmap, config in file, untrusted-input validation
64-byte aligned tensors used in place; architecture/token tables stored in the file
(no hardcoded IDs in C); versioned format; every offset/shape/scale range-checked at
load; loader fuzzed under ASan (~10k mutations here, 0 failures); backward-compatible
extension tensors ignored by older engines.
Our change: for any custom artifact we ship (GGUF variants, packs, vault models),
ship a validator + mutation test, and put config in the artifact, not in the driver.

## 7. Runtime dispatch + deterministic threading
One binary, kernels compiled per ISA (baseline stays portable, no -march; SIMD objects
-O2 without auto-vectorizer because -O3 bloats tails), table picked at load, named in
the log line. Thread split only where output is split-invariant; small GEMMs stay
single-thread; pool spins ~0.1 ms then sleeps.
Our change: log the selected kernel/backend path in every serve banner (we do for some
recipes — make it universal), and treat "threads slower under quota" as a measured
configuration, not a default: pick thread count by measured RTF on the target box.

## 8. Arena overlay + strip processing
Disjoint-lifetime buffers overlay one arena (Cohere 12.5 MiB @10 s); subsampling in
strips so full-resolution maps never materialize; position-row cache is a named
memory/speed trade (--no-pos-cache −7 MiB, +5% time).
Our change: when a recipe is RAM/VRAM-bound, look for lifetime-disjoint overlay and
strip/chunk processing before dropping precision; name cache trades with both numbers.

## 9. Release pipeline converts and smoke-tests in CI
Release workflow: clean runners convert models from upstream checkpoints, smoke-
transcribe, build static musl binaries (zig cc), emit MODELS-LICENSE.txt + SHA256SUMS;
installer verifies sha256 per file. Converter is deterministic (byte-identical here).
Our change: catalog entries pin artifact sha256 + converter version; landing checks
already blob-sha files — extend to the model artifact hash and a one-command smoke
that runs from a fresh clone.

## 10. Silence/ablation gate is per-path, not per-engine
Tiny/Accurate: silence/noise/tone → empty. Cohere path: silence hallucinates.
Our change: every ASR/audio recipe runs silence+noise ablation on the exact served
path (model+flags), and VAD-gates where it fails — same lesson as buzzasr pitfall,
now proven to be path-specific within one engine.

## Direct deployment candidate
tstt itself as `asr/tstt` local-CPU recipe:
Accurate 117 MB, WER 2.40/3.80 (50+50 utts), RTF 0.0146 on this quota-bound VM,
dirty RAM ~15 MiB — English ASR with no GPU, no Colab quota, no network.
Cohere Nano CPU RTF 0.055 / WER 1.97/2.79 vs our Colab Nano RTF 0.062 / 927 MiB VRAM:
local CPU is comparable for batch English/multilingual (zh untested here, Cantonese
not in its 14 languages — Koelony/buzzasr keep that lane).
