# asr/tstt — local CPU speech-to-text (spelabs-ai/tstt v0.5.0)

GREEN 2026-12-28 local VM deep test (pinned 25a4f66). C99 engine, libc+libm,
runtime SIMD dispatch, int8 mmap'd models. No GPU / Colab quota / network after setup.

```bash
python3 gen.py setup --model accurate     # or tiny | cohere
python3 gen.py run --model accurate hello.wav
python3 gen.py run --model cohere --lang en hello.wav
```

| Model | Size | WER clean/other (50+50 utts) | RTF -t1 (quota VM) | Dirty RAM |
|---|---:|---:|---:|---:|
| tiny (13M CTC) | 14 MB | 4.04 / 5.36% | 0.009 | ~12 MiB |
| accurate (114M TDT) | 117 MB | 2.40 / 3.80% | 0.0146 | ~15 MiB |
| cohere nano (456M, 14 lang) | 446 MB | 1.97 / 2.79% | 0.055 | ~23 MiB |

Pitfalls: Cohere silence hallucination (VAD-gate); release Accurate lacks row sums
(gen.py adds them, load 45→1.8 ms); threads can hurt under CPU quota; 16 kHz WAV only;
Cantonese unsupported; zh untested in deep test. Licences: engine MIT,
NVIDIA models CC-BY-4.0, Cohere Apache-2.0.
Full report: [docs/tstt-deep-test.md](../../docs/tstt-deep-test.md) +
[docs/tstt-workflow-optimization.md](../../docs/tstt-workflow-optimization.md).
Upstream issue: https://github.com/spelabs-ai/tstt/issues/21
