# Hy-MT3-1.8B deep test — 2026-12-18 (GREEN, free T4)

Tencent `tencent/Hy-MT3-1.8B-GGUF` Q8_0 rev 02969629 (Apache 2.0,
arXiv:2611.27673), llama.cpp b12847 prebuilt CUDA, Tesla T4 (kyu009009).
Load ~70 s incl. download; VRAM 2,517 MiB ctx8192; decode 80.4 tok/s;
mean latency 0.32 s/segment. Worker: `translation/hy-mt3-1.8b/gen.py`
(manual, unwired).

## Pitfall: silent CPU fallback
Missing cudart libs / `/usr/lib64-nvidia` in LD_LIBRARY_PATH -> llama.cpp
runs CPU at 4 tok/s, VRAM 0, no error. Symlink cudart `libc*.so*` next to
llama-server and include both dirs (gen.py does). Source CUDA build on
2-core VM abandoned (26% at ~9 min); use official prebuilt asset.

## Battery (78 hand-checked segments, chrF++)
HK Traditional->EN 69.9; medical zh->EN 72.3; Cantonese->EN 60.0;
Cantonese->written Chinese 51.2; EN->HK Traditional 29.5; EN->Cantonese
34.7 (chrF++ into Chinese understates adequacy — gap real but smaller).
Overall mean 50.6. Numbers 27/27 semantically exact; terminology 13/18;
simplified-character leakage ~1 char in zh output; Cantonese output
genuinely colloquial (唔使/佢/我哋/買咗) with occasional errors.

Weak spots: medical EN->zh (bismuth rendered as lead character, dual
therapy mistranslated, vonoprazan left untranslated, one Japanese kanji
for biopsy), idiom mistranslations (pineapple bun, silk-stocking milk
tea literal), mainland-flavoured register into zh. zh->EN directions are
the strong side; verify medical EN->zh before clinical use.
