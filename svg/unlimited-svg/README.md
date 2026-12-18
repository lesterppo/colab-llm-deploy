# Unlimited-SVG — image -> editable SVG worker (batch, not served)

Baidu `baidu/Unlimited-SVG` (MIT, arXiv:2612.24780): 3.3B MoE, image ->
editable SVG program (named `<g id>` layers, real `<text>` elements).
**GREEN on free T4 2026-12-18** (ppoppo2052). Manual VM-side worker, not
wired. Deep test: [docs/unlimited-svg-deep-test.md](../../docs/unlimited-svg-deep-test.md).

## Run it
Upload `gen.py` + input PNGs, set `/content/svg_config.json`
(`{"inputs":["/content/in.png"],"out_dir":"/content/svg_out"}`),
exec_detach, download `*.svg` outputs. Input padded to 2048x2048 gray
(vendor card), prompt `<image> SVG:`, greedy, cap 8192 tokens.

## Load-bearing T4 patches (pitfall 24) — all in gen.py, do not remove
- **transformers==4.46.3** + tokenizers==0.20.3 pin; torch 2.14.1+cu130 kept.
- **BF16-emulated + eager only**: FP16 dies `masked_scatter_` Half-vs-Float;
  sdpa rejected by remote code.
- **Safetensors header stream-rewrite**: checkpoint header has no
  `__metadata__`, streamed `low_cpu_mem_usage+device_map=cuda` load dies
  NoneType.get; card `state_dict=load_file` branch RAM-OOMs (12 GB).
  gen.py stream-rewrites header adding `format=pt`, then streams to GPU.
- **Chunked query-row SAM attention monkeypatch** (12 modules,
  mathematically identical): vendor global attention materializes
  attn_bias [1,12,16384,16384] at 2048px = 12 GiB alloc OOM on T4.

## Measured (2026-12-18, 7 ground-truth cases)
Valid XML **7/7**, embedded raster **0/7**, truncation 0/7, SSIM
0.79-0.99 (illustration 0.992, logo 0.970, icon 0.962), chart text 9/9,
diagram 6/6, Chinese sign 3/3 exact as editable `<text>`; logo wordmark
comes out as letter paths (visually exact, not editable text). Photo-ish
input posterizes (stylization, SSIM 0.588) without garbage. **Peak VRAM
8,879 MiB**, 20-83 s/image.
