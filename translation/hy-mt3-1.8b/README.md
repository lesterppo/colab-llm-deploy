# Hy-MT3-1.8B — translation worker (batch, not served)

Tencent Hy-MT3-1.8B (Apache 2.0, arXiv:2611.27673): dedicated MT, 102
languages incl. Cantonese. Official `tencent/Hy-MT3-1.8B-GGUF` Q8_0
(1.91 GB, rev 02969629). **GREEN on free T4 2026-12-18** (kyu009009).
Manual VM-side worker, not wired. Deep test:
[docs/hy-mt3-1.8b-deep-test.md](../../docs/hy-mt3-1.8b-deep-test.md).

## Run it
Upload `gen.py` + `/content/hymt3_config.json`
(`{"segments":[{"source":"...","target":"English"}]}`), exec_detach,
read `/content/hymt3_out.json`. Prompt template (vendor):
`Translate the following text into {target}. Note that you should only
output the translated result without any additional explanation:\n{source}`
Decoding: temperature 0.7, top_p 0.6, top_k 20, repeat_penalty 1.05.

## Load-bearing rules
- llama.cpp **b12847** official Ubuntu CUDA-12.8 prebuilt + cudart asset
  (source CUDA build on 2-core VM is >60 min — do not build).
- **LD_LIBRARY_PATH = server dir + cudart libs + `/usr/lib64-nvidia`**
  (pitfall 22): missing cudart/libcuda = silent CPU fallback (4 tok/s,
  VRAM 0). Symlink cudart `libc*.so*` next to llama-server.
- `-ngl 99 -c 8192 --jinja`. Load ~70 s incl. download, **VRAM 2,517 MiB**,
  decode **80.4 tok/s**, mean 0.32 s/segment.

## Measured (2026-12-18, 78 hand-checked segments, chrF++)
HK Traditional->EN 69.9, medical zh->EN 72.3, Cantonese->EN 60.0,
Cantonese->written Chinese 51.2, EN->HK Traditional 29.5, EN->Cantonese
34.7 (chrF++ into Chinese understates adequacy). Numbers 27/27
semantically exact, simplified-character leakage ~1 char, Cantonese
output genuinely colloquial. **Weak: medical EN->zh** (bismuth->lead
character, dual therapy mistranslated, vonoprazan untranslated) and
idioms; mainland-flavoured register into zh. Verify medical EN->zh
output before use.
