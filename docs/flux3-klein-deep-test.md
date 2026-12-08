# FLUX 3 Image Klein (distilled) — deep test on Colab T4 (2026-12-08)

Black Forest Labs FLUX 3 Image Klein distilled (5.6B transformer,
FLUX Kommunity License, gated upstream). Route that fits free T4:
ComfyUI **v0.41.1** + ComfyUI-GGUF, Unsloth `UD-Q4_K_XL` transformer
(3.93 GB, ungated `unsloth/flux-3-image-klein-GGUF`), INT8 Qwen3-VL-4B
encoder (4.859 GB) + flux2 VAE (0.336 GB) from the ungated
`KoalaNation/FLUX-3-KLEIN-MODELS` mirror, CLIPLoader type `flux3`,
1024×1024, 16 steps, CFG 1.0, euler/simple, `--lowvram`, no prompt
upsampler (prompts are full scene captions). Recipe:
`image/flux3-klein/` + `deploy_media.py --model flux3-klein` (t2i wired;
edit needs a hand-written gen_config `edit_image`, see gen.py).

**Verdict: GREEN.** Peak VRAM **11,809 MiB** t2i / 8,801 MiB edit;
peak RAM 7.21 GB. t2i **235–245 s/image**; edit 550–565 s/image.

## Samples (seed 42 unless noted)

| # | Test | Score | Time | Assessment |
|---|------|-------|------|------------|
| 01 | Photoreal portrait: elderly HK woman, silver bun, green cardigan, green/cream tram, golden hour | 9/10 | 235.1 s | Excellent; all elements present. Background signage gibberish pseudo-Chinese (not requested text) |
| 02 | Typography poster: "MUSE SPARK" / "MODEL TEST DAY" / "8 DECEMBER 2026" | **10/10** | 240.1 s | All three text lines exact, orange circle overlaps title as prompted, no extra text |
| 03 | Counting flat-lay: 5 red apples, 3 blue mugs, 1 blank notebook, 2 yellow pencils | **10/10** | 240.1 s | Counts exact, clean composition, no extras |
| 04 | HK neon: 茶餐廳 red neon + 凍檸茶 turquoise sign, Mong Kok rain, red taxi | 9/10 | 240.1 s | Both Chinese signs exact; small background signs gibberish |
| 05 | Edit 01 → snowy winter night, polite instruction ("Edit this photograph: change… keep the same…") | **2/10** | 565.3 s | Instruction largely ignored: near-identical to source, still golden hour, no snow. Identity preservation perfect, transformation failed |
| 05b | Edit retry, forceful full-scene description, seed 7 | 9/10 | 550.3 s | Heavy falling snow, snow on tram roof/shoulders/hair, deep blue night, warm tram windows; same woman/pose/framing/tram |
| 06 | Portrait prompt repeated, seed 43 | 9/10 | 245.1 s | Consistent composition/quality, different face and tram angle |

## Caveats

- **Edit prompting is the weak point**: write a forceful description of the
  target scene, not a polite edit instruction — 2/10 vs 9/10 on the same
  source image. Budget ~9–10 min per edit vs ~4 min t2i.
- Unrequested background text renders as gibberish (signage in 01/04/06);
  requested text — Latin and Chinese — was exact in 02/04.
- Encoder/VAE come from a third-party ungated mirror because the BFL repo
  is gated; transformer GGUF is Unsloth's. Licence of the underlying model
  is the FLUX Kommunity License — check before commercial use.
- No prompt upsampler in this route: short prompts underperform; write
  full scene captions (~80–120 words worked well).
