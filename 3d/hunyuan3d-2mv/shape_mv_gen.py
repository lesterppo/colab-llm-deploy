#!/usr/bin/env python3
"""Hunyuan3D-2mv (multi-view) shape generation on Colab T4 (VM-side).

Front+back dict input; MVImageProcessorV2 maps front=0/back=2 and the
conditioner handles any view subset via view_idxs. Defaults are the
official mv example: 50 steps, octree 380, guidance 5.0 (pipeline
default), num_chunks 20000, seed 1234 for comparability with the
2.1 single-image run.

CPU-RAM fix carried over from 2.1: upstream from_single_file
safetensors-loads the 4.93GB fp16 ckpt to CPU and instantiates
~2.46B params in fp32 on CPU (~9.9GB) before .to(cuda, fp16) ->
memcg OOM-kill in Colab's 12GB cgroup. Here modules instantiate
directly fp16 on CUDA (default device/dtype) and the safetensors
load is mmap-backed via safe_open. Rembg runs as a separate process.
"""
import argparse, json, os, sys, time, traceback, types

STATUS = "/content/hy3dmv_status.json"
state = {"stage": "start", "t0": time.time(), "timings": {}}

def mark(stage, **kw):
    state["stage"] = stage
    state.update(kw)
    state["elapsed_s"] = round(time.time() - state["t0"], 1)
    with open(STATUS, "w") as f:
        json.dump(state, f, indent=2)
    print(f"[hy3dmv] {stage} t={state['elapsed_s']}s {kw}", flush=True)

def timed(name, fn):
    t = time.time()
    out = fn()
    state["timings"][name] = round(time.time() - t, 1)
    mark(name + "_done")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", default="/content/front.png")
    ap.add_argument("--back", default="/content/back.png")
    ap.add_argument("--out-dir", default="/content/out")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=380)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--num-chunks", type=int, default=20000)
    ap.add_argument("--repo", default="/content/hy3d2")
    ap.add_argument("--rembg-one", default="", choices=["", "front", "back"],
                    help="rembg a single view and exit. MUST be one process "
                         "per image: rembg on a second 1120x2240 image in the "
                         "same process OOM-killed at 11.69GB anon RSS "
                         "(2026-12-05, memcg).")
    ap.add_argument("--rembg-only", action="store_true",
                    help="only remove backgrounds (front+back), write "
                         "front_rgba.png/back_rgba.png, exit. Separate "
                         "process from shape load (12GB cgroup).")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    mark("start", args=vars(args))

    import torch
    state["gpu"] = torch.cuda.get_device_name(0)
    state["vram_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    state["torch"] = torch.__version__
    mark("gpu", gpu=state["gpu"], vram_total_mib=state["vram_total_mib"])

    # pymeshlab only used by postprocessors; stub so imports succeed.
    stub = types.ModuleType("pymeshlab")
    class _MeshSet:
        def __init__(self, *a, **k):
            raise RuntimeError("pymeshlab stub: postprocessors not available")
    stub.MeshSet = _MeshSet
    sys.modules.setdefault("pymeshlab", stub)
    sys.path.insert(0, args.repo)

    if args.rembg_only or args.rembg_one:
        def _rembg():
            import numpy as np
            from PIL import Image
            from hy3dgen.rembg import BackgroundRemover
            remover = BackgroundRemover()
            cov = {}
            todo = [(args.rembg_one, getattr(args, args.rembg_one))] if args.rembg_one else [("front", args.front), ("back", args.back)]
            for name, path in todo:
                img = Image.open(path).convert("RGB")
                out = remover(img)
                out.save(os.path.join(args.out_dir, f"{name}_rgba.png"))
                cov[name] = round(float((np.asarray(out.split()[-1]) > 10).mean()), 4)
            state["alpha_coverage"] = cov
        timed("rembg", _rembg)
        mark("rembg_only_done", alpha_coverage=state["alpha_coverage"])
        print("REMBG_DONE", flush=True)
        return

    from PIL import Image
    import numpy as np
    images = {}
    cov = {}
    for name in ("front", "back"):
        im = Image.open(os.path.join(args.out_dir, f"{name}_rgba.png")).convert("RGBA")
        images[name] = im
        cov[name] = round(float((np.asarray(im.split()[-1]) > 10).mean()), 4)
    mark("rgba_loaded", alpha_coverage=cov, views=list(images))

    def _load():
        # mmap-backed safetensors load: tensors stay file-backed until
        # load_state_dict copies them into the CUDA fp16 params.
        import safetensors.torch as st_torch
        from safetensors import safe_open
        def _mmap_load_file(path, device="cpu"):
            out = {}
            with safe_open(path, framework="pt", device=device) as f:
                for k in f.keys():
                    out[k] = f.get_tensor(k)
            return out
        st_torch.load_file = _mmap_load_file
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        torch.set_default_device("cuda")
        try:
            return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                "tencent/Hunyuan3D-2mv",
                subfolder="hunyuan3d-dit-v2-mv",
                variant="fp16",
                use_safetensors=True,
                device="cuda",
            )
        finally:
            torch.set_default_device(None)
            torch.set_default_dtype(prev_dtype)
    pipe = timed("load_shape_model", _load)
    state["vram_after_load_mib"] = torch.cuda.max_memory_allocated() // 2**20
    mark("loaded", vram_peak_mib=state["vram_after_load_mib"])

    def _gen():
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        return pipe(
            image=images,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            octree_resolution=args.octree,
            num_chunks=args.num_chunks,
            generator=gen,
            output_type="trimesh",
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
