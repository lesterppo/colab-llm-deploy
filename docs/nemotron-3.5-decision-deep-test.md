# Nemotron 3.5 Decision 8B GGUF — deep test (2026-12-20, free T4)

Route: community DMix Q6_K GGUF 7.0 GB, llama.cpp b13335 prebuilt
CUDA 12.8, `/v1/systemone`, `-ngl 99 -fa on -c/-b/-ub 8192`.
Load 111.1 s, VRAM 9,489 MiB @8k / 13,027 @16k needle, p50
0.195 s/decision. Licence OpenMDW 1.1 (model); community quant.

Phase 1 (n=122 own labelled): noul 44/44 (ECE 0.004), choice 47/47
(ECE 0.019), score 19/31 exact / 96.8% within-1 (ECE 0.297,
overconfident). aiXdecision 90-item battery verbatim: 87.8% vs
aiXdecision-4B 86.7% recorded, p50 0.195 vs 0.234 s, ECE 0.086 vs
0.048. Extensive phase 2: total 223 graded, phase-2 n=101 acc
91.1%; hard-subset confidence bands: >=0.99 acc 96.2% (n=79).
Robustness: paraphrase/negation/order-shuffle stable; abstention
mixed (no-evidence p 0.009–0.626); needle correct 4k/6k/16k;
multi-question shared-state no speedup, agreement 1.0.
Converter claim (labelled): 479/480 same answer as BF16.
Gaps: score exact weak, 128k untested, BF16 parity unverified,
fine-tuning untested. Recipe: decision/nemotron-3.5-decision-8b/.
