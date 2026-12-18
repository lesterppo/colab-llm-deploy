# MiniCPM5-15B-A2.5B Q4_K_M on Colab T4

GREEN 2026-12-18 (kyu009009): official OpenBMB GGUF 9.12GB, llama.cpp
**b12847** (model-card minimum — older builds do not know the arch;
repo pin bumped b12669 -> b12847 for this), peak VRAM 9,767 MiB @ctx
32768, decode ~88-91 tok/s, tools 11/12 thinking-on (6/12 off — keep
thinking ON for tool use), reasoning 10/10, Chinese 5/5, code 4/4,
needle 2/2 @7k/30k. Forced `tool_choice` ignored. Frozen agent/scorer
only, not a T4 training base. Full evidence:
[docs/minicpm5-15b-a25b-deep-test.md](../../docs/minicpm5-15b-a25b-deep-test.md).

Two routes:
- Served: `python3 deploy.py deploy --model minicpm5-15b-a25b-q4`
  (models.json llamacpp recipe, ctx 32768, `--min-p 0` via llama_args).
  Wrapper assembled from the proven manual route; not re-run as wrapper.
- Manual VM-side: upload `setup.sh`, run it detached; it downloads
  llama.cpp b12847 + cudart + GGUF and serves on 127.0.0.1:18080.
  `LD_LIBRARY_PATH` must include the llama/cudart dirs and
  `/usr/lib64-nvidia` or the server silently falls back to CPU.
