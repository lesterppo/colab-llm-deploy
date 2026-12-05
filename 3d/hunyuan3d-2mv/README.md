# hunyuan3d-2mv — front+back multi-view shape + 2.1 PBR paint on free Colab T4

Hybrid: Tencent **Hunyuan3D-2mv** (2.0 family, multi-view shape,
official repo @ `f8db630`, weights `tencent/Hunyuan3D-2mv`
subfolder `hunyuan3d-dit-v2-mv`) with front+back images →
**Hunyuan3D-2.1 PBR paint** (see ../hunyuan3d-2.1/). Proven GREEN
2026-12-05 on a free T4 (kyu110110), same AI lighthouse-keeper
robot as the 2.1 single-image run, plus a generated true back view.

```bash
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"  # this VM only
python3 3d/hunyuan3d-2mv/deploy_hunyuan3d_mv.py \
    --front front.png --back back.png --out ./out
# --shape-only skips paint; --steps/--octree/--seed parameterize shape.
```

Stage scripts are the proven run's scripts; the wrapper chains them
with bank-early downloads but has not been re-run end-to-end.

## Proven numbers (2026-12-05, T4 15,360 MiB, py3.13, torch 2.14.1+cu130)

| Stage | Time | Peak VRAM | Notes |
|---|---|---|---|
| Provision | ~8 s | — | kyu110110 first try (kyu008008 had a live session, untouched) |
| Setup (clone 2.0+2.1, pins, paint CUDA builds) | 249 s | — | transformers==4.57.3 + diffusers==0.35.2, same pair as 2.1 |
| Rembg front (incl. 1.02 GB bria-rmbg download) | ~100 s | CPU | alpha coverage 0.371 |
| Rembg back (own process, model cached) | 70.8 s | CPU | alpha coverage 0.365; same-process second image OOM-killed (pitfall 1) |
| Shape weights download + load | 120.2 s | 5,001 MiB | snapshot pulls BOTH .ckpt + .safetensors (9.9 GB); mmap + CUDA-instantiate fix (pitfall 2) |
| Shape gen (50 steps, octree 380, guidance 5.0, seed 1234) | 237.2 s | **5,802 MiB** | sampling 1.96 s/step + volume decode 132 s |
| Paint load (incl. 6.5 GB paint + DINO downloads) | 244.0 s | 6,747 MiB | 2.1 paint pipeline, front-image conditioning |
| Paint (40k remesh, 6 views @512, texture 2048) | 108.2 s | **13,268 MiB** | Lanczos 4× instead of RealESRGAN, as in 2.1 |

Outputs: `shape.glb` 7,293,560 B (202,551 verts / 405,180 faces,
bbox 0.860×1.994×0.687, winding consistent, **not watertight**,
euler −32, 8 components — main 405,122 faces + tiny floaters,
14 degenerate); `textured_pbr.glb` 1,350,028 B (25,794 verts /
40,000 faces, UVs, albedo + metallicRoughness at 1024²).
Generation core (shape gen + paint) = 345 s ≈ 5.8 min; clean cold
end-to-end ≈ 22 min of stage time (downloads dominate).

## Head-to-head vs Hunyuan3D-2.1 single-image (same character, same day)

| | 2mv front+back + 2.1 paint | 2.1 single front |
|---|---|---|
| Shape model | 1.1B DiT (2.0), guidance 5.0, octree 380 | 3.3B DiT, guidance 7.5, octree 384 |
| Shape gen / peak VRAM | **237.2 s / 5,802 MiB** | 267.8 s / 7,916 MiB |
| Shape mesh | 405,180 faces, euler −32, 8 comps | 433,170 faces, euler −38, 5 comps |
| Paint | 2.1 PBR, 108.2 s / 13,268 MiB | 2.1 PBR, 104.2 s / 13,271 MiB |
| Textured GLB | 1.35 MB, 25,794 verts / 40k faces | 1.38 MB, 26,622 verts / 40k faces |
| Back geometry | **Correct**: no hat windows on back (windows at sides), coat back pockets centered + collar, plain head back | Hallucinated: front hat windows mirrored onto back, coat pockets faint/at sides |
| Front geometry | Face soft (eyes/smile mostly texture), hat shorter/wider, emblem rounder | **Better**: eyes+smile in geometry, taller hat, square emblem plate, boot laces |
| Back texture | No face/emblem bleed; stripes + pockets correct (paint still front-conditioned, geometry guides it) | Coherent, but back windows painted to match hallucinated geometry |

Verdict: multi-view input buys **back correctness** (the thing a
single view cannot know) and a lighter/faster shape stage; the
newer 2.1 shape model still wins front detail. If you can generate
a consistent back view, 2mv shape + 2.1 PBR paint is the better
game-character pipeline; front-only, 2.1 remains the pick.

Multi-view API notes: `image={"front": ..., "back": ...}` — any
subset of front/left/back/right works (`MVImageProcessorV2`
view2idx front=0, left=1, back=2, right=3; conditioner uses
view_idxs). Official examples use front+left+back; front+back
alone is valid and was this test. Paint has no multi-view input in
either family — final texture is front-conditioned in both runs.

## Pitfalls (hit live; fixes are in the scripts)

1. **Rembg: one process per image.** Front+back rembg in one
   process OOM-killed on the second 1120×2240 image (11.69 GB anon
   RSS, memcg, silent death, stale status file). `--rembg-one
   front|back` per process; back then took 70.8 s. (2.1's single
   rembg survived — it is the second image that kills.)
2. **Shape load CPU-RAM OOM, same as 2.1.** Upstream
   `from_single_file` safetensors-loads 4.93 GB to CPU and
   instantiates ~2.46B params fp32 on CPU. Fix in
   `shape_mv_gen.py`: mmap-backed `safe_open` load + default
   device/dtype so modules instantiate fp16 on CUDA. Observed RSS
   peak ~4.5 GB, load VRAM 5,001 MiB.
3. **Snapshot download doubles**: `smart_load_model` allow-pattern
   fetches both `model.fp16.ckpt` and `.safetensors` (9.9 GB for a
   4.93 GB model). Harmless on Colab bandwidth, counts in cold time.
4. Pins/builds/paint pitfalls are inherited from
   ../hunyuan3d-2.1/README.md (transformers/diffusers pair, bpy +
   basicsr stubs, rasterizer/painter builds, trimesh decimation).
5. `colab.py stop` returned success three times but the runtime
   stayed listed IDLE and still answered console (no unassign in
   this CLI version); free-tier idle reclaim takes it. Also: the
   isolated `--registry-file` session token keeps working when
   another agent flips the VM-global active account mid-run — do
   not flip it back if that account is running someone else's job.

## Files

- `deploy_hunyuan3d_mv.py` — host wrapper (provision → setup →
  rembg×2 → mv shape → bank GLB → 2.1 paint → PBR merge → stop).
- `vm_setup_mv.sh` — clone 2.0+2.1, pins, paint CUDA builds.
- `shape_mv_gen.py` — VM mv shape driver (`--rembg-one` modes,
  status JSON, VRAM/timing capture).
- Paint + PBR merge + verify/render are reused from
  ../hunyuan3d-2.1/ (`paint_gen.py`, `make_pbr_glb.py`,
  `verify_render.py` — now a proper z-buffer rasterizer with
  barycentric UV sampling, replacing the speckled splat previews).

License note: Hunyuan3D-2mv/2.1 weights+code are under Tencent's
community license (not OSI; territory restrictions) — check before
commercial/game use.
