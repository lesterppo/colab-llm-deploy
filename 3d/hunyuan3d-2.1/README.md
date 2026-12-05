# hunyuan3d-2.1 — image-to-3D character on free Colab T4

Tencent Hunyuan3D-2.1 (official repo @ `82920d6`, weights
`tencent/Hunyuan3D-2.1`): **single** front image → shape mesh →
PBR-textured mesh. Proven GREEN 2026-12-05 on a free T4
(kyu008008; kyu009009 returned capacity first, one fallback used).
Input was an AI-generated chibi robot lighthouse keeper, front view,
white background, 1120×2240.

```bash
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"  # this VM only
python3 3d/hunyuan3d-2.1/deploy_hunyuan3d.py --image character.png --out ./out
# --shape-only skips paint; --steps/--octree/--seed parameterize shape.
```

The stage scripts (`vm_setup.sh`, `shape_gen.py`, `paint_gen.py`) are
the proven run's scripts. The host wrapper chains them with bank-early
downloads but has **not** been re-run end-to-end as a wrapper.

## Proven numbers (2026-12-05, T4 15,360 MiB, py3.13, torch 2.14+cu130)

| Stage | Time | Peak VRAM | Notes |
|---|---|---|---|
| Provision | ~15 s | — | after one capacity fail + account fallback |
| Clone official repo | ~10 s | — | shallow, then pinned commit |
| Shape deps pip | 13 s | — | trimesh/rembg/onnxruntime etc. |
| Background removal | 154.6 s | CPU | incl. 1.02 GB bria-rmbg model download (rembg 2.0.89 default); alpha coverage 0.371 |
| Shape weights download | 77 s | — | 6.9 GB fp16 ckpt from HF, unauthenticated |
| Shape model load | 38.2 s | 7,053 MiB | with mmap + CUDA-instantiate fix (pitfall 1) |
| Shape gen (50 steps, octree 384, guidance 7.5, seed 1234) | 267.8 s | **7,916 MiB** | sampling 2.07 s/step (~104 s) + volume decode ~150 s |
| Paint setup (pip + rasterizer/painter builds) | ~190 s | — | incl. failed basicsr attempts |
| Paint + DINOv2-giant download | ~3 min | — | 6.5 GB paint + ~2.3 GB dino |
| Paint model load (cached) | 57.9 s | 6,746 MiB | device_map=cuda + mmap fix (pitfall 2) |
| Paint (40k remesh, 6 views @512, texture 2048) | 104.2 s | **13,271 MiB** | one handled 2.42 GB alloc-fail warning in bake |

Outputs: `shape.glb` 7,797,344 B (216,543 verts / 433,170 faces,
Y-up, bbox 0.846×1.995×0.689, winding consistent, **not watertight**,
euler −38, 5 components — main 433,006 faces + 4 tiny floaters,
15 degenerate faces); `textured_pbr.glb` 1,376,428 B (26,622 verts /
40,000 faces after paint remesh, UVs, albedo + metallicRoughness
embedded; maps saved at 1024²). Previews rendered + eyeballed
front/three-quarter/back for both: lighthouse hat with lamp room and
windows, red/white stripes, teal coat, brown boots, coherent back.

Cold end-to-end is ~17–20 min, almost all of it downloads/setup.
Generation core (shape gen + paint, models resident) is ~6.2 min at
these settings; upstream Gradio defaults (octree 256) decode faster.

## Claim check (the post that prompted this)

- "Front/back photos → 3D": **not Hunyuan3D-2.1.** 2.1 is single-image
  (`shape_pipeline(image=...)`; Gradio `MV_MODE = 'mv' in model_path`).
  Multi-view was Hunyuan3D-2mv in the 2.0 family. Do not feed a back
  image to 2.1.
- "L4 (24GB) or T4 (16GB)": T4 works for both stages sequentially.
  Official VRAM: shape 10 GB, texture 21 GB, both 29 GB — but paint
  at reduced settings (6 views @512, texture 2048) peaked at
  13,271 MiB on T4. `--low_vram_mode` in 2.1 only empties cache
  (CPU offload is commented out).
- "A few minutes, 0.5–1 compute units": generation core ~6 min here;
  cold setup+downloads ~3× that. Free T4 = 0 units. L4 is a paid-tier
  GPU, so the unit claim is plausible there, unverified here.

## Pitfalls (all hit live; fixes are in the scripts, do not re-learn)

1. **CPU RAM OOM on model load is the Colab killer, not VRAM.**
   Upstream shape `from_single_file` torch.loads the 6.9 GB ckpt to
   CPU and instantiates 3.3B params in fp32 on CPU before
   `.to(cuda, fp16)`: 11.6 GB anon RSS → memcg OOM-kill in Colab's
   12 GB cgroup, silently (no traceback, process just gone; check
   `dmesg`). Fix in `shape_gen.py`: `torch.load(mmap=True)` +
   `set_default_device('cuda')`/`set_default_dtype(fp16)` during
   `from_pretrained`, and run rembg as a **separate process**
   (`--rembg-only`, then `--rgba`).
2. **Paint load OOMs the same way** (diffusers loads all components
   to CPU first; 11.58 GB anon). Fix in `paint_gen.py`:
   `device_map="cuda"` + `low_cpu_mem_usage` + mmap torch.load, then
   `reset_device_map()` because upstream calls `pipeline.to('cuda')`
   which diffusers forbids under an active device map.
3. **Pin transformers==4.57.3 + diffusers==0.35.2.** Colab ships
   transformers 5.24 (DINOv2 attention renamed q_proj vs
   attention.query → conditioner state_dict mismatch) and diffusers
   0.43 (needs huggingface-hub≥1.32; transformers 4.x needs <1.0).
4. **pymeshlab/bpy/basicsr**: pymeshlab latest (2025.7) installs fine
   (upstream pin 2022.2 has no py3.13 wheel) but shape path stubs it
   anyway (only postprocessors use it). `bpy` has no py3.13 wheel —
   stubbed, OBJ→GLB via trimesh, then `make_pbr_glb.py` re-embeds
   metallic/roughness (trimesh drops them; MTL keeps map_Pm/map_Pr).
   `basicsr`/`realesrgan` don't build on py3.13 — paint falls back
   to Lanczos 4× instead of RealESRGAN (texture sharpness lower,
   bake/PBR unchanged). This is the one quality delta vs upstream.
5. **Builds**: `custom_rasterizer` builds for sm_75 with
   `TORCH_CUDA_ARCH_LIST=7.5 pip install -e . --no-build-isolation`
   (import only after `import torch`). Mesh painter script calls
   absent `python3-config` — compile manually with sysconfig
   EXT_SUFFIX after `pip install pybind11`.
6. **trimesh 5.x decimation API**: upstream
   `simplify_quadric_decimation(40000)` positional now means
   `percent` and raises. `paint_gen.py` pre-decimates with
   `face_count=40000` and passes `use_remesh=False`.
7. `pytorch-lightning` (latest 2.6.6) is required by paint's UNet
   module import; upstream pin 1.9.5 is unusable on py3.13.
8. Paint texture is baked at 2048 but `save_mesh(downsample=True)`
   writes 1024² maps. Upstream defaults are texture 4096 /
   render 2048 / 8 views @768 in Gradio — untested on T4, likely
   over the 13.3 GB peak headroom.

## Files

- `deploy_hunyuan3d.py` — host wrapper (provision → setup → rembg →
  shape → bank GLB → paint → download → PBR merge → stop).
- `vm_setup.sh` — clone + pins + CUDA builds on the VM.
- `shape_gen.py` — VM shape driver (`--rembg-only` / `--rgba` modes,
  status JSON, VRAM/timing capture).
- `paint_gen.py` — VM paint driver (separate process, full card).
- `verify_render.py` — local GLB stats + CPU preview renders
  (proper z-buffer triangle rasterizer, barycentric UV sampling;
  needs trimesh. Upgraded 2026-12-05 — the original face-centroid
  splat previews speckled and showed far-side features through
  gaps in back views.)
- `make_pbr_glb.py` — local metallicRoughness embed (needs pygltflib).

License note: Hunyuan3D-2.1 weights/code are under Tencent's
community license (not OSI; territory restrictions apply) — check
before commercial/game use.
