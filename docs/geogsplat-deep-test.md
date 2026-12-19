# GeoGSplat deep test — 2026-12-19 (GREEN, free T4)

GeoGSplat (`Comedy/GeoGSplat`, Apache-2.0, arXiv:2610.36760; code
github `comedy0913/GeoGSplat` @ `dee6bca`), Tesla T4 15360 MiB cc7.5,
torch 2.14.1+cu130, python 3.13 (vendor spec py3.11/torch2.8/cu128),
ppoppo2052. 65,536 Gaussians/scene; prediction gaussians [1,65536,59],
points [1,65536,3], anchors [1,4096,3], all finite. Model load 3.57 s,
VRAM after load 1.31 GiB. Worker: `3d/geogsplat/gen.py` +
`pytorch3d_stub/` (manual, unwired).

## Build route (pitfall 28)
Strategy 1 of cap 2 succeeded; no conda/py311 fallback needed.
- `pip gsplat==1.5.3` wheel, JIT-compiles for sm_75 on **first render**
  (`TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2`): **692.7 s incl. first render**
  on the 2-CPU free tier, cached per VM. First session was reclaimed
  mid-JIT and recreated on the same account — budget for a redo.
- **PyTorch3D not built**: sole use is `knn_points` in
  geometry_decoder, replaced by an exact pure-torch cdist+topk stub
  (squared dists, chunked over queries) in `pytorch3d_stub/`.
- Checkpoint 1.4 GB HF download 21.5 s; deps ~9 s
  (einops/plyfile/safetensors/iopath/ninja pins in gen.py).

## Dtype probe (laughing_buddha)
- **BF16 vendor default: OOM on T4** fresh process (tried allocate
  9.00 GiB, 11.78 GiB in use; SDPA math-path materialization, no BF16
  tensor cores on sm_75).
- FP32: 9.37/9.55/9.76 s repeats, peak 3.38 GiB, PSNR 27.066.
- **FP16 patch (recommended)**: fp32 Predictor + `autocast(float16)`
  monkeypatch (vendor offers bf16/fp32 only): **3.41 s, peak 2.70 GiB,
  PSNR 27.057, SSIM 0.8638**, render-vs-fp32 PSNR 52.47 dB, finite.

## Battery (fp32, input-view PSNR/SSIM, 4 views 256x256)
| scene | PSNR | SSIM | latency |
|---|---|---|---|
| computer_lab | 32.45 | 0.955 | 9.27 s |
| kitchen | 29.54 | 0.906 | 9.04 s |
| carved_dragon | 28.91 | 0.876 | 8.74 s |
| laughing_buddha | 27.07 | 0.864 | 9.11 s |
| blue_roof_church | 25.08 | 0.735 | 9.19 s |
| plush_bird | 16.82 | 0.716 | 8.82 s |

Peak VRAM 3.38 GiB throughout. Novel-view renders produced for all six.
Ablations (buddha): shuffled poses 27.07 -> **14.20 dB** / SSIM 0.507
(poses really used, stub geometry path live); 2 input views 20.70 dB,
3 views 23.21 dB (PSNR over all 4 GT views). Synthetic checker-sphere:
black-bg held-out (fp16) **22.25 dB** / 0.849; white-bg held-out
15.23 dB / 0.761 with black speckle artifacts (training background is
black — keep scene backgrounds dark).

## PLY export (buddha)
`gaussians.ply` 65,536 verts, 59 props (xyz, f_dc x3, f_rest x45,
opacity, scale x3, rot x4), 15.47 MB, all finite; `points.ply` /
`centers.ply` 65,536 verts xyz+rgb, 0.98 MB each. Valid for splat viewers.

Weak spots: plush_bird background/brick smearing (16.8 dB); white-bg
speckle; fp32 9.5 s/scene vs paper 0.3-1.2 s (newer GPU + bf16) — the
fp16 patch closes most of the gap; 11.5 min first-render JIT per VM.
