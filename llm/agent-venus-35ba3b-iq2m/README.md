# Agent-Venus-35BA3B IQ2_M — LLM worker (manual VM-side)

inclusionAI/Agent-Venus-35BA3B (Ant Group Venus Team, 22 Dec 2026,
Apache-2.0): multimodal agent finetune of Qwen4-35B-A3B, 35B total /
3B active headline, 56.8B tensor elements incl. ~20B PLE n-gram
table. Served from bartowski imatrix GGUF **IQ2_M 25.51 GB** +
mmproj-f16 0.90 GB via llama.cpp **b13598** prebuilt CUDA 12.8.
**GREEN on free T4 2026-12-28** (ppoppo205). OpenAI-compatible
endpoint `http://127.0.0.1:18080`, ctx 32768 proven.

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py   # llama.cpp b13598 + 26.4 GB download, ~7.5 min
python3 /content/serve.py 32768   # or 16384; health+smoke+VRAM probe
python3 /content/gen.py
# MTP speed variant (ctx16384):
python3 /content/serve.py 16384 '["--spec-type","draft-mtp","--spec-draft-n-max","2"]'
```

## Load-bearing rules / pitfalls

- **PLE lazy flags mandatory**: `--load-mode mmap --lazy-mode on
  -ot per_layer_token_embd=CPU`. The 11.52 GB PLE table stays on
  disk; RAM used only ~2.4–3.4 GB of 12.7 GB, page cache absorbs
  rows. Without this the 25.5 GB file cannot fit VRAM+RAM.
- **First-ever prompt is slow**: 158 s cold (lazy page-in of GPU
  tensors + PLE rows); warm smoke 1.7 s, TTFT ~0.28 s. Budget a
  warm-up request after every fresh download/restart on cold disk.
- Port **18080**, not 8080 (Colab's own). `--cache-ram 1024`.
- `LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
  or silent CPU fallback (verify VRAM ~14 GB + tok/s together).
- **Thinking ON for agent/math**: parallel tool calls and
  sqrt(2025)+cbrt(729) failed thinking-off, passed thinking-on.
  Exact/format/CJK short answers fine thinking-off (battery mode).
  Toggle per request: `chat_template_kwargs.enable_thinking`.
- GUI grounding answers may come as bbox JSON
  `{"x":[x0,x1],"y":[yc]}` (0–1000) instead of a point — parse both.
  Server warns Qwen-VL wants `--image-min-tokens 1024` for
  grounding; not needed for 5/6 synthetic in-box (6/6 bbox-aware),
  untested with the flag.
- IQ2_M is the floor quant that fits: non-PLE body ~13.0 GiB.
  IQ3_XXS (27.92 GB, body ~15.4 GB) does **not** fit 15,360 MiB
  with mmproj+KV — do not attempt on T4.
- MTP head is in the quant (blk.40 nextn tensors ignored without
  `--spec-type draft-mtp`): +27% decode, +558 MiB VRAM, draft
  acceptance 146/166 on counting probe.

## Measured (2026-12-28, free T4 15,360 MiB cc7.5, 12.7 GB RAM, 2 CPU)

Download 25,512,939,680 B model in 417 s (8 range streams,
~61 MB/s) + mmproj 899,283,648 B in 5 s; setup total 450 s.
Cold load 186 s ctx16384; warm reload 60 s ctx32768 / 84 s MTP.
VRAM 14,039 MiB @16k, 14,295 @32k, 14,597 @16k+MTP, peak observed
14,793 (MTP+vision). RAM used 2.4–3.4 GB.
Decode 41.6 tok/s short, 36.6 long-gen, 40.1 @31.3k ctx;
**53.0 tok/s with MTP**. Prefill ~745–749 tok/s @7–15k,
714 @31k. TTFT 0.28 s warm. Needle exact @7,333 / 14,633 /
31,308 prompt tokens.
Battery **47/51 exact-graded as-run, 48/51 grader-corrected**
(temp 0, thinking off): coding 6/6 executed, tools 7/8, GUI 5/6
point-format (6/6 bbox-aware), vision 4/4, math 4/5, logic 3/3,
JSON/instruction 6/6, 繁中/廣東話 5/6 (6/6 corrected), multiturn
3/3, needle 2/2 in-battery, stability 20/20 + no loop.
Vendor claims (19/20 agentic benchmarks vs base, OSWorld 83.1)
are vendor-labelled, **not reproduced**: no OSWorld/browser/
desktop harness run; synthetic GUI grounding only.
Wrapper adapted from proven drivers, **not re-run as a wrapper**.
