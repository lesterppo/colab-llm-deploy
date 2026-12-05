#!/usr/bin/env python3
"""Hunyuan3D-2.1 PBR paint on Colab T4 (VM-side, separate process from shape).

Sequential stage: shape model is NOT loaded here, so the full 15GB card is
available to paint. Reduced from upstream defaults for T4: 6 views @512,
texture 2048 (upstream 4096), render 2048 (matches RealESRGAN 4x of 512).
"""
import argparse, json, os, sys, time, traceback

STATUS = "/content/paint_status.json"
state = {"stage": "start", "t0": time.time(), "timings": {}}

def mark(stage, **kw):
    state["stage"] = stage
    state.update(kw)
    state["elapsed_s"] = round(time.time() - state["t0"], 1)
    with open(STATUS, "w") as f:
        json.dump(state, f, indent=2)
    print(f"[paint] {stage} t={state['elapsed_s']}s {kw}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="/content/out/shape.glb")
    ap.add_argument("--image", default="/content/input.png")
    ap.add_argument("--out", default="/content/out/textured.obj")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--texture-size", type=int, default=2048)
    ap.add_argument("--render-size", type=int, default=2048)
    ap.add_argument("--repo", default="/content/hy3d21")
    args = ap.parse_args()
    mark("start", args=vars(args))

    paint_dir = os.path.join(args.repo, "hy3dpaint")
    os.chdir(paint_dir)
    sys.path.insert(0, paint_dir)
    sys.path.insert(0, args.repo)

    import torch
    state["gpu"] = torch.cuda.get_device_name(0)
    try:
        from torchvision_fix import apply_fix
        apply_fix()
        mark("torchvision_fix_applied")
    except Exception as e:
        mark("torchvision_fix_skipped", error=str(e)[:200])

    # bpy (Blender-as-module, pinned 4.0 upstream) has no py3.13 wheel and
    # is only used by convert_obj_to_glb; stub it and convert with trimesh.
    import types as _types
    sys.modules.setdefault("bpy", _types.ModuleType("bpy"))
    import textureGenPipeline as tgp
    def _convert_obj_to_glb(obj_path, glb_path):
        import trimesh
        scene = trimesh.load(obj_path, force="scene")
        scene.export(glb_path)
    tgp.convert_obj_to_glb = _convert_obj_to_glb
    # basicsr/realesrgan do not build on Colab py3.13 (metadata generation
    # fails, verified 2026-12-05 for both PyPI and git). Replace the
    # RealESRGAN 4x enhancer with Lanczos 4x so paint can run; texture
    # sharpness is lower than upstream, geometry/PBR bake unchanged.
    try:
        import basicsr  # noqa: F401
        mark("esrgan_available")
    except Exception:
        from PIL import Image as PILImage
        class _LanczosSuper:
            def __init__(self, config=None):
                pass
            def __call__(self, image):
                return image.resize((image.width * 4, image.height * 4), PILImage.LANCZOS)
        tgp.imageSuperNet = _LanczosSuper
        state["super_resolution"] = "lanczos4x (basicsr/realesrgan unbuildable on py3.13)"
        mark("esrgan_fallback_lanczos")
    Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig = tgp.Hunyuan3DPaintPipeline, tgp.Hunyuan3DPaintConfig

    # Diffusers loads every paint component to CPU before .to(cuda):
    # 11.58GB anon RSS, memcg OOM-killed on Colab (verified 2026-12-05).
    # Force device_map=cuda + low_cpu_mem_usage on the pipeline load.
    import diffusers
    _orig_fp = diffusers.DiffusionPipeline.from_pretrained.__func__
    def _fp_cuda(cls, *a, **k):
        k.setdefault("low_cpu_mem_usage", True)
        try:
            pipe = _orig_fp(cls, *a, device_map="cuda", **k)
            # upstream then calls pipeline.to('cuda'), which diffusers
            # forbids while a device map is active; components are already
            # on cuda, so drop the map and let .to() be a no-op.
            try:
                pipe.reset_device_map()
            except Exception:
                pass
            return pipe
        except TypeError:
            return _orig_fp(cls, *a, **k)
    diffusers.DiffusionPipeline.from_pretrained = classmethod(_fp_cuda)

    # Paint weights are .bin pickles; mmap them like the shape ckpt.
    import torch as _torch
    _orig_tload = _torch.load
    def _mmap_tload(path, *a, **k):
        k.setdefault("mmap", True)
        try:
            return _orig_tload(path, *a, **k)
        except Exception:
            k.pop("mmap", None)
            return _orig_tload(path, *a, **k)
    _torch.load = _mmap_tload
    conf = Hunyuan3DPaintConfig(max_num_view=args.views, resolution=args.resolution)
    conf.multiview_cfg_path = os.path.join(paint_dir, "cfgs/hunyuan-paint-pbr.yaml")
    conf.realesrgan_ckpt_path = os.path.join(paint_dir, "ckpt/RealESRGAN_x4plus.pth")
    conf.texture_size = args.texture_size
    conf.render_size = args.render_size

    # Upstream remesh calls trimesh.simplify_quadric_decimation(40000)
    # positionally; trimesh>=5 interprets that as `percent` and raises.
    # Pre-decimate to 40k faces here and pass use_remesh=False.
    import trimesh as _trimesh
    _m = _trimesh.load(args.mesh, force="mesh")
    _before = len(_m.faces)
    if _before > 40000:
        _m = _m.simplify_quadric_decimation(face_count=40000)
    remesh_path = os.path.join(os.path.dirname(args.out), "white_mesh_remesh.obj")
    _m.export(remesh_path)
    state["remesh_faces"] = [int(_before), int(len(_m.faces))]
    mark("remeshed", faces=state["remesh_faces"])

    t = time.time()
    pipe = Hunyuan3DPaintPipeline(conf)
    state["timings"]["load_paint_models"] = round(time.time() - t, 1)
    state["vram_after_load_mib"] = torch.cuda.max_memory_allocated() // 2**20
    mark("loaded", vram_peak_mib=state["vram_after_load_mib"])

    t = time.time()
    out = pipe(mesh_path=remesh_path, image_path=args.image, output_mesh_path=args.out, use_remesh=False)
    state["timings"]["paint"] = round(time.time() - t, 1)
    state["vram_peak_mib"] = torch.cuda.max_memory_allocated() // 2**20
    state["output_obj"] = out
    for p in [args.out, args.out.replace(".obj", ".glb")]:
        if os.path.exists(p):
            state[os.path.basename(p) + "_bytes"] = os.path.getsize(p)
    mark("painted", vram_peak_mib=state["vram_peak_mib"])
    print("PAINT_DONE", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["error"] = f"{type(e).__name__}: {e}"[:2000]
        state["traceback"] = traceback.format_exc()[-4000:]
        mark("fatal", error=state["error"][:500])
        traceback.print_exc()
        sys.exit(1)
