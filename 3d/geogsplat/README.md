# GeoGSplat — posed views -> 3D Gaussians worker (batch, not served)

`Comedy/GeoGSplat` (Apache-2.0, arXiv:2610.36760; code
github `comedy0913/GeoGSplat` @ `dee6bca`): feed-forward 3D Gaussian
splatting from posed views (256x256), 65,536 Gaussians/scene, PLY export.
**GREEN on free T4 2026-12-19** (ppoppo2052). Manual VM-side worker, not
wired into deploy.py/deploy_media.py. Deep test:
[docs/geogsplat-deep-test.md](../../docs/geogsplat-deep-test.md).

## Run it
Upload `gen.py` (+ `pytorch3d_stub/`) + `/content/geogsplat_config.json`
(`{"example":"laughing_buddha","precision":"fp16patch"}` or
`{"inputs_npz":...}` with images/intrinsics/camera_to_world), exec_detach,
read renders + PLY + `run.json` from the out dir.

## Load-bearing rules (pitfall 28)
- **Vendor BF16 default OOMs the T4** (tried 9.00 GiB alloc, 11.78 GiB in
  use; SDPA math path, no BF16 cores on sm_75). Recommended
  `precision:"fp16patch"` = fp32 Predictor + `autocast(float16)`
  monkeypatch: **3.41 s/scene, 2.70 GiB**, buddha PSNR 27.06 (~fp32
  27.07, render-vs-fp32 52.5 dB). Plain fp32: 9.5 s/scene, 3.38 GiB.
- **PyTorch3D not built**: sole use is `knn_points` in
  geometry_decoder, replaced by the exact pure-torch cdist+topk stub in
  `pytorch3d_stub/` (gen.py also writes it to /content/stubs).
- **gsplat==1.5.3 wheel JITs for sm_75 on first render**: 692.7 s incl.
  first render (2-CPU free tier, `TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2`),
  cached per VM. Budget ~12 min to first image; a session reclaim
  mid-JIT means redoing it.
- Vendor pins py3.11/torch2.8/cu128; proven on py3.13/torch 2.14.1+cu130.
  Checkpoint 1.4 GB HF download ~21.5 s; model load 3.57 s.

## Measured (2026-12-19, fp32 unless noted)
Bundled examples input-view PSNR/SSIM: computer_lab 32.45/0.955,
kitchen 29.54/0.906, carved_dragon 28.91/0.876, laughing_buddha
27.07/0.864, blue_roof_church 25.08/0.735, plush_bird 16.82/0.716
(background smearing). Shuffled poses 27.07 -> **14.20 dB** (poses really
used); 2 views 20.70 dB, 3 views 23.21 dB (all-4-view PSNR). Synthetic
black-bg held-out (fp16) 22.25 dB; white-bg held-out 15.23 dB with black
speckle (training bg is black — keep backgrounds dark). PLY export
valid: gaussians.ply 65,536 verts / 59 props / 15.47 MB, all finite.
Wrapper assembled from the proven stage scripts, not re-run as wrapper.
