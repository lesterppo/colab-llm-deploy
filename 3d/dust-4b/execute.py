#!/usr/bin/env python3
"""Sandboxed execution of ONE untrusted Dust/Sand3D program -> GLB.

WARNING LICENCE: Dust-4B weights are CC BY-NC 4.0 (research only);
assets generated from them inherit that restriction. Sand3D is Apache 2.0.

Proven 2026-12-18 on Colab T4 VM: uv Python 3.13 venv with bpy==5.2.5 +
sand3d @ git v1.7.0. Setup:
  pip install -q uv && uv python install 3.13
  uv venv --python 3.13 /content/dust/venv313
  uv pip install --python /content/dust/venv313/bin/python \
    "bpy==5.2.5" "sand3d @ git+https://github.com/Sandflow-ai/sand3d@v1.7.0" \
    trimesh matplotlib numpy

Usage (host/VM shell, NOT inside the venv):
  python3 execute.py program.py out.glb [--venv /content/dust/venv313]

The generated program runs in a subprocess with a 60s timeout, temp cwd,
clean environment (no credentials/secrets), and rlimits. Network-off via
unshare -n was NOT permitted on Colab in the proven run — that limitation
stands; do not run untrusted programs anywhere with credentials present.
"""
import argparse, os, resource, subprocess, sys, tempfile

RUNNER = r'''
import ast, sys, os
prog_path, glb_path = sys.argv[1], sys.argv[2]
program = open(prog_path).read()
tree = ast.parse(program)
defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
builds = any(isinstance(x, ast.Call) for n in tree.body
             if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
             for x in ast.walk(n))
if defs and not builds:
    program += f"\n\n{defs[0]}()\n"
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
exec(program, {"__name__": "__main__"})
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
print("MESH_OBJECTS", len(objs))
for o in objs:
    print("PART", o.name, len(o.data.vertices), len(o.data.polygons),
          [round(v, 4) for v in o.dimensions])
bpy.ops.export_scene.gltf(filepath=glb_path)
print("EXPORTED", glb_path, os.path.getsize(glb_path))
'''


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (512 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("glb")
    ap.add_argument("--venv", default="/content/dust/venv313")
    ap.add_argument("--timeout", type=int, default=60)
    a = ap.parse_args()
    prog = os.path.abspath(a.program)
    glb = os.path.abspath(a.glb)
    with tempfile.TemporaryDirectory() as td:
        runner = os.path.join(td, "run_one.py")
        open(runner, "w").write(RUNNER)
        env = {"PATH": "/usr/bin:/bin", "HOME": td, "TMPDIR": td}
        r = subprocess.run(
            [os.path.join(a.venv, "bin", "python"), runner, prog, glb],
            cwd=td, env=env, timeout=a.timeout, preexec_fn=_limits,
            capture_output=True, text=True)
    print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-4000:], file=sys.stderr)
    print("returncode", r.returncode, "glb_exists", os.path.exists(glb))
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
