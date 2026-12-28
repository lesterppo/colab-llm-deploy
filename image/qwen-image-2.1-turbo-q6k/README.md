# Qwen-Image-2.1-Turbo Q6_K — image worker (manual VM-side)

Qwen/Qwen-Image-2.1-Turbo (8-step distilled, 7B DiT) via
stable-diffusion.cpp **prebuilt master-1352-400a530** linux
cuda12, m9ter1a GGUF **Q6_K denoiser 5.95 GB** + unsloth
Qwen3-VL-8B-Instruct UD-Q4_K_XL text encoder 5.15 GB +
mmproj-F16 1.16 GB (editing) + Comfy-Org VAE 0.68 GB.
**GREEN on free T4 2026-12-28** (cyc236ha). Generation +
editing + real alpha + 2048².
**Licence: Qwen Research Licence — NON-COMMERCIAL ONLY.**

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py   # sd.cpp prebuilt + 12.9 GB weights, ~93 s
python3 /content/gen.py all # 9-item battery -> /content/out/*.png
python3 /content/gen.py 02  # single item by number
```

gen.py items are the proven battery (tram EN, 香港茶餐廳 exact
繁體, MUSE CAFÉ 繆斯咖啡 exact, counting, spatial, transparent,
edit-to-green, 2048², wrong-schedule ablation); edit ITEMS for
custom prompts, keep the schedule below.

## Load-bearing rules / pitfalls

- **Turbo schedule**: 8 steps, CFG 1.0, euler, `--sigmas
  1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,
  0.414568,0.0`. Ablation note: default schedule (no --sigmas)
  also produced a coherent image at 8 steps — sigmas change the
  look, not success/failure, on the one seed tested.
- Cold CLI per image: 1024² txt2img **84–91 s/img** (mean 88.8,
  n=7), peak VRAM ~10.0–10.1 GB; ~35 s is encoder+denoiser
  reload. Resident sd-server untested (derived ~45–50 s/img).
- Edit peak **14,373 MiB** (<1 GB headroom); 2048² + `--vae-tiling`
  363.5 s, peak 12,961 MiB, no tiling seams.
- Outputs are RGBA; transparent prompt gives real alpha
  (corners α=0), opaque items carry alpha minima 133–253 —
  flatten downstream if your consumer assumes opaque.
- Incidental/background text is gibberish; prompted main signage
  text was exact 2/2 (single seed each, not a rate).
- DogukanUrker GGUF (same filename) is the untested fallback if
  m9ter1a ever fails to load; source-build route untested.

## Measured (2026-12-28, free T4 15,360 MiB cc7.5, 12 GB RAM)

Battery 8/8 graded PASS + ablation coherent: EN adherence,
繁體 5/5 exact, 中英混排 exact incl. É, counting 5/5 apples,
spatial correct, alpha real, edit preserves composition,
2048² coherent. See docs/qwen-image-2.1-turbo-deep-test.md.
Wrapper adapted from proven leg drivers, not re-run as wrapper
on a fresh box.
