#!/usr/bin/env python3
"""One-kick Hunyuan3D-2.1 image-to-3D on Colab T4 (host side).

Proven run it reproduces: 2026-12-05, free Colab T4 (kyu008008),
single front image -> shape GLB (216,543 verts / 433,170 faces,
peak VRAM 7,916 MiB, gen 267.8 s at 50 steps / octree 384) ->
PBR paint (40k-face remesh, 6 views @512, texture 2048,
peak VRAM 13,271 MiB, paint 104.2 s). Stage scripts are the proven
run's scripts; this wrapper chains them with bank-early downloads
(shape GLB lands locally before paint starts). The wrapper itself
has not been re-run end-to-end as a wrapper.

Usage:
  python3 deploy_hunyuan3d.py --image character.png [--out DIR]
      [--session hunyuan3d21] [--gpu T4] [--steps 50] [--octree 384]
      [--seed 1234] [--shape-only] [--keep]

Flow: new session -> upload vm_setup.sh + shape_gen.py + paint_gen.py
+ input -> setup (clone official repo @82920d6, pinned deps, build
rasterizer/painter) -> rembg as its OWN process -> shape process ->
download shape.glb/obj immediately -> paint process -> download
textured.* -> local PBR GLB merge (make_pbr_glb.py, needs pygltflib)
-> stop session unless --keep.

Prerequisites: lesterppo/hermes-colab-cli installed + authenticated;
override with COLAB_PY. On this VM also export
PYTHONPATH="$HOME/.local/lib/python3.12/site-packages" before running
(PYTHONNOUSERSITE break). Quota: if `new` fails capacity/quota,
switch account once or wait; do not retry-loop.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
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
        raise SystemExit(f"Timed out waiting for {label}; check VM logs.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="single front-view image")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--session", default="hunyuan3d21")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--shape-only", action="store_true")
    ap.add_argument("--keep", action="store_true", help="do not stop session")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    registry = os.path.join(args.out, ".registry.json")
    run = Runner(args.session, registry)
    t0 = time.time()
    try:
        print("[1/6] provision")
        run.c("new", "-s", args.session, "--gpu", args.gpu, timeout=600)
        print(run.console(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"))
        print("[2/6] upload + setup (clone, pins, CUDA builds)")
        for f in ["vm_setup.sh", "shape_gen.py", "paint_gen.py"]:
            run.upload(os.path.join(HERE, f), f"/content/{f}")
        run.upload(os.path.abspath(args.image), "/content/input.png")
        run.launch("bash /content/vm_setup.sh", "/content/setup.log")
        run.wait_status("/content/hy3d_setup_status.json", 25, "setup",
                        {"setup_done"})
        print("[3/6] background removal (own process; see README pitfall 1)")
        run.launch("python3 /content/shape_gen.py --rembg-only",
                   "/content/rembg.log")
        run.wait_status("/content/hy3d_status.json", 15, "rembg",
                        {"rembg_only_done"})
        print("[4/6] shape generation")
        run.launch(
            "python3 /content/shape_gen.py --rgba /content/out/input_rgba.png "
            f"--steps {args.steps} --octree {args.octree} --seed {args.seed}",
            "/content/shape.log")
        st = run.wait_status("/content/hy3d_status.json", 30, "shape",
                             {"exported"})
        print(f"  mesh: {st.get('vertices')} verts / {st.get('faces')} faces, "
              f"peak VRAM {st.get('vram_peak_mib')} MiB")
        for f in ["shape.glb", "shape.obj", "input_rgba.png"]:
            run.download(f"/content/out/{f}", os.path.join(args.out, f))
        print(f"  banked shape.glb in {args.out}")
        if not args.shape_only:
            print("[5/6] PBR paint (separate process, full card)")
            run.launch("python3 /content/paint_gen.py", "/content/paint.log")
            st = run.wait_status("/content/paint_status.json", 30, "paint",
                                 {"painted"})
            print(f"  paint peak VRAM {st.get('vram_peak_mib')} MiB")
            for f in ["textured.glb", "textured.obj", "textured.mtl",
                      "textured.jpg", "textured_metallic.jpg",
                      "textured_roughness.jpg"]:
                run.download(f"/content/out/{f}", os.path.join(args.out, f))
            print("[6/6] local PBR GLB merge (albedo + metallicRoughness)")
            r = sh(sys.executable, os.path.join(HERE, "make_pbr_glb.py"),
                   "--dir", args.out, timeout=300)
            print(r.stdout.strip() or r.stderr.strip()[-500:])
        print(f"DONE in {time.time() - t0:.0f}s -> {args.out}")
        print("Verify/render locally: python3 verify_render.py "
              f"{os.path.join(args.out, 'textured_pbr.glb')} "
              f"--out-prefix {os.path.join(args.out, 'preview_textured')}")
    finally:
        if not args.keep:
            # stop fails with --registry-file (wrapper quirk); stop bare.
            try:
                colab("stop", "-s", args.session, timeout=300)
                print(f"session {args.session} stopped")
            except Exception as e:
                print(f"WARNING: stop failed, stop manually: {e}")
            if os.path.exists(registry):
                os.remove(registry)  # contains session token


if __name__ == "__main__":
    main()
