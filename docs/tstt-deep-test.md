# spelabs-ai/tstt deep test — local VM, 2026-12-28

Verdict: **GREEN** (with named caveats). Pinned `25a4f6602c93e3d04a7bf45077aecb45f444cc42`
(v0.5.0, pushed 2026-12-27), MIT engine, 245 stars / 23 forks / 9 open issues at screening.
Machine: this VM, x86-64 AMD EPYC 9D25, AVX-512+VNNI present, gcc 13.3, 4 vCPU but
~1.5 CPU shared quota — absolute RTF and thread scaling are quota-bound, not bare-metal.

## What it is
C99 speech-to-text engine, libc+libm only, runtime SIMD dispatch
(scalar/SSE2/AVX2/AVX-VNNI/AVX-512 here; NEON/dotprod/FP16 on arm64; WASM SIMD).
Runs NVIDIA NeMo Conformer/FastConformer (CTC/TDT), Cohere Transcribe 2, Whisper,
after one-time offline conversion to a flat mmap'd `.tstt` file (int8 per-channel default).

## Measured here
- Clone 9.2 MB / 149 files, 3.6 s. `make -j4` 21.2 s. Binary 373 KB, stripped 363,832 B
  (claim 290–420 KB ✓), `ldd` = libm+libc only ✓.
- `make test` PASS in 2m26s: kernel tests 14,204 checks ×2 (plain+ASan/UBSan), 5 kernel
  tables; serve fuzz 20k+50k iterations, 65,513+163,138 checks; loader corpus 21 tiny
  model variants (f32/q8/q4/f16 × CTC/TDT/Cohere/Whisper shapes) ~10k mutations, 0 failures;
  WAV 33 cases (10 rejected as expected); threads bit-identical activations+transcripts
  -t 1/2/3 on 9 models; row-sums equivalence + bad-sum rejection; serve live PASS;
  segmenter parity 21/21. Skipped legs: real-model loader mutations + Cohere style guard
  (models not in repo tree), WASM, arm64, Whisper/Parakeet-0.6B conversion.
- Release assets sha256-verified against release digests: tiny.q8 (13.9 MB),
  accurate.q8 (116.5 MB), cohere_nano.q8 (445.6 MB).
- Converter reproducibility: Tiny `.nemo` (47 MB) converted locally in 5.8 s
  (`--quant q8 --fold-ln`, venv torch 2.16.0+cpu, install 3m29s/1.1 GB) →
  **byte-identical sha256 to the release asset**. Deterministic converter proven.
- Quant A/B, Tiny, LibriSpeech test-clean first 50 utts (328.3 s, 915 ref words, own WER):
  f32 52.7 MB WER 3.93% RTF 0.0249; **q8 13.9 MB WER 4.04% (+1 edit) RTF 0.0133**;
  q4 8.6 MB WER 4.92% RTF 0.0129 (unpacks to int8 at load: file-size win only).
- WER/RTF, 50+50 LibriSpeech utts, -t 1, avx512+vnni:
  Tiny clean 4.04% / other 5.36%, RTF 0.0091/0.0089.
  Accurate (TDT) clean **2.40%** / other 3.80%, RTF 0.0146 both
  (vendor full-set 2.40/5.30; our other-subset is first-50, easier).
  Cohere Nano clean **1.97%** / other 2.79%, RTF 0.055/0.057.
  Accurate --ctc 3.50% (TDT head worth ~1.1 pp here); --attn-f32 2.62% (int8 attention
  not worse on this sample); --dequant RTF 0.052 + 1.2 s load (int8 path is the point).
- Kernel A/B Accurate clean -t 1: avx512+vnni RTF 0.0146; --no-vnni (avx2) 0.0375 (2.6×);
  --baseline (SSE2) 0.1147 (7.8×) and WER 2.51% (+1 edit — documented: float code around
  exact int8 GEMMs can differ by a word across CPU families).
- Threads: -t 4 was *slower* than -t 1 on every leg in this VM (quota contention).
  Transcript hash (Accurate, clean 50) identical for -t 1/2/4 and for avx512+vnni vs
  avx2 (--no-vnni); scalar build = --baseline hash, different (+1 WER edit), scalar
  RTF 0.863 (59× slower than avx512+vnni). Vendor 4-thread scaling (RTF 0.00235)
  NOT reproduced here — quota-bound, not a repo finding.
- Prepared recipe `asr/tstt/gen.py` fresh-proven: clone+build+download+
  sha-verify+rowsums+transcribe in 52 s, correct dictation transcript.
- Load: Accurate release file median 45 ms (row sums computed at load);
  after `tools/add_rowsums.py` (+196 tensors, +0.68 MB) median **1.8 ms**, output identical.
  Finding: release workflow converts Accurate *without* --rowsums (Cohere with), so the
  shipped file misses the 0.6 ms load the benchmarks quote (bench used q8rs).
  Cohere warm load 6–16 ms, cold-cache first load 2.37 s (mmap page-in, disclosed upstream).
- Memory (21.5 s clip, smaps_rollup peak): Tiny RSS 27.5 MiB / private-dirty 11.7;
  Accurate RSS 128.2 / dirty 14.9; Cohere RSS 450.4 / dirty 23.0 (arena 20.4 MiB).
  RSS ≈ mmap'd weights (clean, evictable, shareable); dirty is the real private cost.
- Edge: silence/noise/tone → empty transcript (Tiny+Accurate); empty/10 ms WAV → empty rc0;
  8 kHz WAV rejected rc1; truncated/bad-magic/missing model rejected rc1 with named tensor.
  **Cohere silence hallucination**: 5 s silence → "And then we have the, the, the…" (noise → empty).
  No no-speech gate on Cohere path (Whisper path has one). VAD-gate before Cohere in production.
- Demo dictation (21.5 s synthetic, vendor transcript): Accurate+Cohere near-exact with
  punctuation; Tiny exact words, no punctuation, "to-day".
- Serve: binds 127.0.0.1, preloads in 5 ms, origin check is on WS upgrade (upstream live
  fuzz PASS). Installer not run (curl|sh); script inspected via release asset list + SHA256SUMS.
- Untested: zh/yue audio (FLEURS rows API scan-limit blocked; vendor 14-lang avg 10.5%),
  Whisper + Parakeet-0.6B conversion (torch route proven on Tiny only), WASM/browser,
  arm64/phone, long-audio chunking, GPTQ q4.

## Workflow worth stealing for our model deployments
See [tstt-workflow-optimization.md](tstt-workflow-optimization.md). Short form: move every load-time computation into the converted
artifact; bit-identical-output gate for speed changes; independent reference parity;
same-checkpoint median-of-3 round-robin bench with caveats + reproduce script;
quant choice by resident dirty RAM, not file size; CI converts + smoke-tests + SHA256SUMS.
