#!/usr/bin/env python3
"""Hunyuan3D-2.1 shape generation on Colab T4 (VM-side driver).

Stages write /content/hy3d_status.json so the host can poll without
trusting process liveness. Exports GLB+OBJ to /content/out/ as soon as
the mesh exists (bank-early against free-tier reclamation).
"""
import argparse, json, os, sys, time, traceback, types

STATUS = "/content/hy3d_status.json"
state = {"stage": "start", "t0": time.time(), "timings": {}}

def mark(stage, **kw):
    state["stage"] = stage
    state.update(kw)
    state["elapsed_s"] = round(time.time() - state["t0"], 1)
    with open(STATUS, "w") as f:
        json.dump(state, f, indent=2)
    print(f"[hy3d] {stage} t={state['elapsed_s']}s {kw}", flush=True)

def timed(name, fn):
    t = time.time()
    out = fn()
    state["timings"][name] = round(time.time() - t, 1)
    mark(name + "_done")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="/content/input.png")
    ap.add_argument("--out-dir", default="/content/out")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=384)
    ap.add_argument("--guidance", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--num-chunks", type=int, default=20000)
    ap.add_argument("--repo", default="/content/hy3d21")
    ap.add_argument("--rgba", default="", help="pre-removed-background RGBA; skips rembg in this process")
    ap.add_argument("--rembg-only", action="store_true",
                    help="only remove background, write <out-dir>/input_rgba.png, exit. "
                         "Run this as a SEPARATE process before shape: rembg + shape "
                         "model load in one process OOM-kills on Colab's 12GB cgroup.")
    ap.add_argument("--load-device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mark("start", args=vars(args))

    import torch
    state["gpu"] = torch.cuda.get_device_name(0)
    state["vram_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    state["torch"] = torch.__version__
    mark("gpu", gpu=state["gpu"], vram_total_mib=state["vram_total_mib"])

    # pymeshlab (pinned 2022.2 in upstream requirements) has no py3.13
    # wheel and is only used by postprocessors (FaceReducer etc.), which
    # this shape-only path never calls. Stub it so the package imports.
    stub = types.ModuleType("pymeshlab")
    class _MeshSet:  # pragma: no cover - never instantiated here
        def __init__(self, *a, **k):
            raise RuntimeError("pymeshlab stub: postprocessors not available")
    stub.MeshSet = _MeshSet
    sys.modules.setdefault("pymeshlab", stub)

    sys.path.insert(0, os.path.join(args.repo, "hy3dshape"))

    def _rembg():
        from PIL import Image
        from hy3dshape.rembg import BackgroundRemover
        img = Image.open(args.image).convert("RGB")
        out = BackgroundRemover()(img)
        out.save(os.path.join(args.out_dir, "input_rgba.png"))
        alpha = out.split()[-1]
        import numpy as np
        frac = float((np.asarray(alpha) > 10).mean())
        state["alpha_coverage"] = round(frac, 4)
        return out
    if args.rembg_only:
        timed("rembg", _rembg)
        mark("rembg_only_done", alpha_coverage=state["alpha_coverage"])
        print("REMBG_DONE", flush=True)
        return
    if args.rgba:
        from PIL import Image
        import numpy as np
        image = Image.open(args.rgba).convert("RGBA")
        state["alpha_coverage"] = round(float((np.asarray(image.split()[-1]) > 10).mean()), 4)
        mark("rembg_skipped_rgba_loaded", alpha_coverage=state["alpha_coverage"])
    else:
        image = timed("rembg", _rembg)
        mark("rembg_ok", alpha_coverage=state["alpha_coverage"])

    def _load():
        # Upstream from_single_file torch.loads the 6.9GB fp16 ckpt to CPU
        # and instantiates every module in fp32 on CPU before .to(cuda,
        # fp16): >11.6GB anon RSS, OOM-killed by Colab's 12GB cgroup
        # (verified 2026-12-05, dmesg memcg kill). Two driver-side fixes,
        # no upstream edit: (1) mmap the ckpt so state-dict tensors are
        # file-backed, (2) default device/dtype so modules instantiate
        # directly in fp16 on the GPU.
        _orig_load = torch.load
        def _mmap_load(path, *a, **k):
            k.setdefault("mmap", True)
            try:
                return _orig_load(path, *a, **k)
            except Exception:
                k.pop("mmap", None)
                return _orig_load(path, *a, **k)
        torch.load = _mmap_load
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            if args.load_device == "cuda":
                torch.set_default_device("cuda")
            try:
                return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
            finally:
                if args.load_device == "cuda":
                    torch.set_default_device(None)
        finally:
            torch.set_default_dtype(prev_dtype)
            torch.load = _orig_load
    pipe = timed("load_shape_model", _load)
    state["vram_after_load_mib"] = torch.cuda.max_memory_allocated() // 2**20
    mark("loaded", vram_peak_mib=state["vram_after_load_mib"])

    def _gen():
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        return pipe(
            image=image,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            octree_resolution=args.octree,
            num_chunks=args.num_chunks,
            generator=gen,
        )[0]
    mesh = timed("shape_gen", _gen)
    state["vram_peak_mib"] = torch.cuda.max_memory_allocated() // 2**20
    state["vertices"] = int(len(mesh.vertices))
    state["faces"] = int(len(mesh.faces))
    mark("mesh_ready", vertices=state["vertices"], faces=state["faces"],
         vram_peak_mib=state["vram_peak_mib"])

    glb = os.path.join(args.out_dir, "shape.glb")
    obj = os.path.join(args.out_dir, "shape.obj")
    mesh.export(glb)
    mesh.export(obj)
    state["glb_bytes"] = os.path.getsize(glb)
    state["obj_bytes"] = os.path.getsize(obj)
    mark("exported", glb_bytes=state["glb_bytes"], obj_bytes=state["obj_bytes"])
    print("SHAPE_DONE", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["error"] = f"{type(e).__name__}: {e}"
        state["traceback"] = traceback.format_exc()[-4000:]
        mark("fatal", error=state["error"])
        traceback.print_exc()
        sys.exit(1)
