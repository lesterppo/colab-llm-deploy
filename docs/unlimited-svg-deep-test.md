# Unlimited-SVG deep test — 2026-12-18 (GREEN, free T4)

Baidu `baidu/Unlimited-SVG` (MIT, arXiv:2612.24780), transformers==4.46.3,
BF16-emulated eager, greedy cap 8192, input pad 2048 gray, Tesla T4
(ppoppo2052). Peak VRAM 8,879 MiB; 20-83 s/image.
Worker: `svg/unlimited-svg/gen.py` (manual, unwired).

## T4 route (four failures before GREEN)
1. Card `state_dict=load_file` branch RAM-OOM-killed (12 GB, silent).
2. sdpa unsupported by remote code; streamed load died NoneType.get —
   safetensors header has no `__metadata__`. Fix: stream-rewrite header
   adding `format=pt` + `low_cpu_mem_usage+device_map=cuda`.
3. Vendor SAM global attention materializes attn_bias
   [1,12,16384,16384] at 2048px (12 GiB) OOM FP16 and BF16. Fix: chunked
   query-row attention monkeypatch, 12 modules, mathematically identical.
4. FP16 eager dies `masked_scatter_` Half-vs-Float. BF16-emulated works.

## Battery (7 ground-truth SVG->PNG->SVG, cairosvg re-render)
Valid XML 7/7, embedded raster 0/7, truncation 0/7, named `<g id>` layers.
SSIM: illustration 0.992, logo 0.970, icon 0.962, chart 0.908, Chinese
sign 0.909, diagram 0.788, photo-ish 0.588. Text exact as editable
`<text>`: chart 9/9, diagram 6/6, Chinese sign 3/3 (香港茶餐廳/營業時間/
07:00-22:00); logo wordmark as letter paths + aria-labels (visually exact,
not editable text). Colors near-exact (RGB dist mostly <8). Photo-ish
input posterizes into gradient forms — stylization failure, no garbage.
