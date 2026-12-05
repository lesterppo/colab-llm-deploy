#!/usr/bin/env python3
"""One-kick Hunyuan3D-2mv front+back -> textured mesh on Colab T4.

Hybrid proven 2026-12-05 (kyu110110, free T4): Hunyuan3D-2mv
multi-view shape (front+back dict, 50 steps / octree 380 /
guidance 5.0 / seed 1234; gen 237.2 s, peak VRAM 5,802 MiB,
202,551 verts / 405,180 faces) -> Hunyuan3D-2.1 PBR paint
(40k remesh, 6 views @512, texture 2048; paint 108.2 s, peak
13,268 MiB). Stage scripts are the proven run's scripts; this
wrapper chains them with bank-early downloads but has not been
re-run end-to-end as a wrapper.

Usage:
  python3 deploy_hunyuan3d_mv.py --front front.png --back back.png
      [--out DIR] [--session hunyuan3d2mv] [--gpu T4]
      [--steps 50] [--octree 380] [--seed 1234] [--shape-only] [--keep]

Flow: new session -> upload vm_setup_mv.sh + shape_mv_gen.py +
../hunyuan3d-2.1/paint_gen.py + front/back -> setup (clone 2.0
@f8db630 + 2.1 @82920d6, pinned deps, paint CUDA builds) ->
rembg front and back as SEPARATE processes (one process for both
OOM-kills: 11.69 GB anon RSS on the second image) -> mv shape ->
download shape.glb/obj immediately -> 2.1 PBR paint (front image
conditioning) -> download textured.* -> local PBR GLB merge
(../hunyuan3d-2.1/make_pbr_glb.py, needs pygltflib) -> stop.

Prerequisites: lesterppo/hermes-colab-cli installed + authenticated;
override with COLAB_PY. On this VM also export
PYTHONPATH="$HOME/.local/lib/python3.12/site-packages" first.
Quota: if `new` fails capacity/quota, switch account once or wait;
do not retry-loop.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PAINT_DIR = os.path.join(HERE, "..", "hunyuan3d-2.1")
COLAB_PY = os.environ.get(
    "COLAB_PY", os.path.expanduser("~/workspace/hermes-colab-cli/colab.py"))


def sh(*args, timeout=300):
    return subprocess.run(list(args), capture_output=True, text=True,
                          timeout=timeout)


def colab(*args, timeout=300):
    r = sh(sys.executable, COLAB_PY, *args, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"colab.py {' '.join(args)} failed:\n"
                           f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout.strip()


class Runner:
    def __init__(self, session, registry):
        self.session = session
        self.registry = registry

    def c(self, *args, timeout=300):
        return colab(*args, "--registry-file", self.registry, timeout=timeout)

    def console(self, cmd, timeout=300):
        return self.c("console", "-s", self.session, "--cmd", cmd,
                      timeout=timeout)

    def upload(self, local, remote):
        self.c("upload", "-s", self.session, local, remote)

    def download(self, remote, local):
        self.c("download", "-s", self.session, remote, local, timeout=600)

    def launch(self, cmd, log):
        self.console(f"nohup {cmd} > {log} 2>&1 & echo started")

    def wait_status(self, path, timeout_min, label, done_stages):
        deadline = time.time() + timeout_min * 60
        while time.time() < deadline:
            time.sleep(30)
            try:
                out = self.console(f"cat {path} 2>/dev/null", timeout=180)
                status = json.loads(out[out.index("{"):])
            except Exception:
                print(f"  {label}: status not written yet")
                continue
            print(f"  {label}: stage={status.get('stage')} "
                  f"elapsed={status.get('elapsed_s')}s")
            if status.get("stage") == "fatal":
                raise SystemExit(f"{label} fatal: {status.get('error')}")
            if status.get("stage") in done_stages or status.get("ready"):
                return status
        raise SystemExit(f"Timed out waiting for {label}; check VM logs. "
                         "A dead process with a stale status file usually "
                         "means memcg OOM-kill; check dmesg on the VM.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True, help="front-view image")
    ap.add_argument("--back", required=True, help="back-view image")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--session", default="hunyuan3d2mv")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=380)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--shape-only", action="store_true")
    ap.add_argument("--keep", action="store_true", help="do not stop session")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    registry = os.path.join(args.out, ".registry.json")
    run = Runner(args.session, registry)
    t0 = time.time()
    try:
        print("[1/7] provision")
        run.c("new", "-s", args.session, "--gpu", args.gpu, timeout=600)
        print(run.console(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"))
        print("[2/7] upload + setup (clone 2.0+2.1, pins, CUDA builds)")
        run.upload(os.path.join(HERE, "vm_setup_mv.sh"), "/content/vm_setup_mv.sh")
        run.upload(os.path.join(HERE, "shape_mv_gen.py"), "/content/shape_mv_gen.py")
        run.upload(os.path.join(PAINT_DIR, "paint_gen.py"), "/content/paint_gen.py")
        run.upload(os.path.abspath(args.front), "/content/front.png")
        run.upload(os.path.abspath(args.back), "/content/back.png")
        run.console("mkdir -p /content/out")
        run.launch("bash /content/vm_setup_mv.sh", "/content/setup.log")
        run.wait_status("/content/hy3dmv_setup_status.json", 25, "setup",
                        {"setup_done"})
        print("[3/7] background removal (one process PER image)")
        for view in ("front", "back"):
            run.launch(f"python3 /content/shape_mv_gen.py --rembg-one {view}",
                       f"/content/rembg_{view}.log")
            run.wait_status("/content/hy3dmv_status.json", 15,
                            f"rembg-{view}", {"rembg_only_done"})
        print("[4/7] multi-view shape generation (front+back)")
        run.launch(
            "python3 /content/shape_mv_gen.py "
            f"--steps {args.steps} --octree {args.octree} --seed {args.seed}",
            "/content/shape.log")
        st = run.wait_status("/content/hy3dmv_status.json", 30, "shape",
                             {"exported"})
        print(f"  mesh: {st.get('vertices')} verts / {st.get('faces')} faces, "
              f"peak VRAM {st.get('vram_peak_mib')} MiB")
        for f in ["shape.glb", "shape.obj", "front_rgba.png", "back_rgba.png"]:
            run.download(f"/content/out/{f}", os.path.join(args.out, f))
        print(f"  banked shape.glb in {args.out}")
        if not args.shape_only:
            print("[5/7] Hunyuan3D-2.1 PBR paint (separate process)")
            run.console("cp /content/front.png /content/input.png")
            run.launch("python3 /content/paint_gen.py", "/content/paint.log")
            st = run.wait_status("/content/paint_status.json", 30, "paint",
                                 {"painted"})
            print(f"  paint peak VRAM {st.get('vram_peak_mib')} MiB")
            for f in ["textured.glb", "textured.obj", "textured.mtl",
                      "textured.jpg", "textured_metallic.jpg",
                      "textured_roughness.jpg"]:
                run.download(f"/content/out/{f}", os.path.join(args.out, f))
            print("[6/7] local PBR GLB merge (albedo + metallicRoughness)")
            r = sh(sys.executable, os.path.join(PAINT_DIR, "make_pbr_glb.py"),
                   "--dir", args.out, timeout=300)
            print(r.stdout.strip() or r.stderr.strip()[-500:])
        print(f"[7/7] DONE in {time.time() - t0:.0f}s -> {args.out}")
        print("Verify/render locally: python3 ../hunyuan3d-2.1/verify_render.py "
              f"{os.path.join(args.out, 'textured_pbr.glb')} "
              f"--out-prefix {os.path.join(args.out, 'preview_render')}")
    finally:
        if not args.keep:
            # stop fails with --registry-file (wrapper quirk); stop bare.
            # NOTE: on the proven run stop returned success but the
            # runtime stayed listed IDLE (no unassign); free-tier idle
            # reclaim eventually takes it.
            try:
                colab("stop", "-s", args.session, timeout=300)
                print(f"session {args.session} stopped")
            except Exception as e:
                print(f"WARNING: stop failed, stop manually: {e}")
            if os.path.exists(registry):
                os.remove(registry)  # contains session token


if __name__ == "__main__":
    main()
