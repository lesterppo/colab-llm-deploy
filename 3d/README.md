# 3D

Training a 3D scene on Colab, rather than serving a model or generating
a media file. Two scenes, two image-to-3D generators, plus the reusable
phone viewer:

- [hunyuan3d-2.1/](hunyuan3d-2.1/) — Tencent Hunyuan3D-2.1 single-image
  to textured mesh on a free T4, one command:
  `python3 3d/hunyuan3d-2.1/deploy_hunyuan3d.py --image character.png`
  (GREEN 2026-12-05: shape 216,543 verts/433,170 faces, peak VRAM
  7,916 MiB, gen 267.8 s @50 steps/octree 384; PBR paint 40k remesh,
  6 views @512, peak 13,271 MiB, 104.2 s. Single-image only — multi-view
  was 2mv in 2.0. Read its README before re-running: CPU-RAM OOM on
  model load is the Colab killer, fixes are in the drivers.)

- [hunyuan3d-2mv/](hunyuan3d-2mv/) — Tencent Hunyuan3D-2mv
  front+back multi-view shape + Hunyuan3D-2.1 PBR paint hybrid on a
  free T4, one command:
  `python3 3d/hunyuan3d-2mv/deploy_hunyuan3d_mv.py --front f.png --back b.png`
  (GREEN 2026-12-05: shape 202,551 verts/405,180 faces, peak VRAM
  5,802 MiB, gen 237.2 s @50 steps/octree 380; paint peak
  13,268 MiB, 108.2 s. Back geometry correct where 2.1 single-image
  hallucinated mirrored hat windows; 2.1 front detail still better.
  Rembg must be one process per image or the second OOM-kills.)

- [brush-lighthouse/](brush-lighthouse/) — train a lighthouse-island
  Gaussian splatting scene with Brush 0.3.0 on a free T4, one command:
  `python3 3d/brush-lighthouse/deploy_brush.py`
  (30,000 steps, ~6 min train, mean val PSNR 18.59 dB, proven 2026-11-04).
  Its viewer is the offline embedded-libraries build (see `viewer/`),
  which is the version that actually works on a phone.
- [zanjic-church/](zanjic-church/) — the same pipeline applied to the
  Žanjic island monastery (Mala Gospa, Boka Bay, Montenegro): scene
  script + Brush training that UNDERPERFORMED (30,000 steps, mean val
  PSNR 12.98 dB, foggy — read that README before re-running) and the
  procedural reconstruction that shipped instead, in three resolutions
  up to 327,377 points.
- [viewer/](viewer/) — build a standalone splat-viewer HTML that works
  on a phone with no CDN access: three.js + Spark embedded as base64
  blob modules (including the three.core.js rewrite), a classic-script
  error handler that names the failing step, and a splat load that
  falls back to an embedded version instead of failing silently.
  `python3 3d/viewer/build_standalone.py --ply scene.ply --out scene.html`
  Start here for any new scene's presentation; do not re-derive the
  CDN viewer that failed four times on a real phone.
