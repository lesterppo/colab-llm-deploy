# MiniCPM5-15B-A2.5B Q4_K_M deep test — Colab T4, 2026-12-18

**Verdict: GREEN** (frozen agent/scorer scope only — not a T4 training
base; BF16 safetensors are 30GB and MoE QLoRA is unrealistic in 15GB).
Account kyu009009, no fallback. Recipe: `minicpm5-15b-a25b-q4` in
models.json (llamacpp backend) + manual
[llm/minicpm5-15b-a25b/setup.sh](../llm/minicpm5-15b-a25b/setup.sh).

## Route

Official `openbmb/MiniCPM5-15B-A2.5B-GGUF` /
`MiniCPM5-15B-A2.5B-Q4_K_M.gguf`, 9,115,883,936 bytes, Apache 2.0
(sparse MoE 15B total / 2.5B active, 512k native ctx). llama.cpp
**b12847** (model-card minimum; the "latest" release carried no assets,
so pin build-tag assets) CUDA 12.8 tarball + cudart.
`llama-server -a MiniCPM5-15B-A2.5B --jinja -ngl 99 -fa on --min-p 0
-c 8192` then `-c 32768`, `--parallel 1`. Graded temp 0 / min_p 0;
vendor recommends temp 1.0 / top_p 0.95 with thinking (spot-check passed).

**Pin bump:** repo llama.cpp pin moved b12669 -> b12847 for this arch
(deploy_llm.py + versions.env). Other llamacpp recipes were not retested
on b12847.

T4 evidence: Tesla T4, 15,360 MiB, cc 7.5. VRAM 9,037 MiB after load
@8k (peak 9,069); 9,733 @32k (**peak 9,767 MiB**). Load 129.1s cold
@8k, 6.0s warm restart @32k. First-request warmup 93.4s wall (graph
capture), then steady. Decode **~88-91 tok/s** (~3x Nanbeige4.3-3B's
29.2). Prefill 252 tok/s short, 1,559.5 @7,027-tok needle, 982.9
@30,018-tok needle.

## Scores (own battery)

- Tools 12 cases: **6/12 thinking-off, 11/12 thinking-on**. Thinking-off
  zero-call fails include "I don't have access to external tools";
  thinking-on fixed single/parallel/nested-args/enum/multiturn/
  error-recovery with exact name+args; Chinese tool request passed.
  **Forced `tool_choice` ignored in both modes** (cat joke; same failure
  as Nanbeige/OCC-4B).
- Coding **4/4 executed** (dedupe, fix avg, merge intervals, balanced
  brackets). Reasoning **10/10 corrected** (as-run 9/10, grader
  string-miss on `\frac{3}{8}`). Chinese **5/5**. Instruction **3/4**
  (hierarchy case refused the ignore but violated the one-word rule).
  Needle **2/2** at 7,027 and 30,018 prompt tokens.
- Thinking toggle via `chat_template_kwargs.enable_thinking`: ON ->
  traces in `reasoning_content`, clean content, mean wall 0.56s;
  OFF -> verbose CoT inline in content, mean wall 1.84s. **Keep
  thinking ON for tool use** (vendor default).

Vs Nanbeige4.3-3B: reasoning 10/10 vs 8/8, needle at longer ctx
(30.0k vs 18.9k), zh 5/5 vs 3/3, code 4/4 vs 2/2, decode ~90 vs
29.2 tok/s, at higher VRAM (9,767 vs 7,053 MiB peak @32k).
