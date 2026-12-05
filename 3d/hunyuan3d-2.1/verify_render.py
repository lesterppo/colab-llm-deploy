#!/usr/bin/env python3
"""Verify a GLB locally and render CPU preview PNGs (no GPU/OpenGL).

Renderer: proper z-buffer triangle rasterizer (numpy + PIL) with
barycentric UV texture sampling and Lambert shading from face
normals; clay grey when the GLB has no base-color texture, vertex
colors interpolated when present. Replaces the old face-centroid
splat renderer, whose sparse splats speckled and let far-side
features (face/eyes) show through gaps in back views.
"""
import argparse, json, os, sys
import numpy as np

try:
    import trimesh  # noqa: E402
except ImportError:  # local pylibs fallbacks used in the proven runs
    for _p in ("~/workspace/hunyuan3d-2mv-test/work/pylibs",
               "~/workspace/hunyuan3d-21-test/work/pylibs"):
        sys.path.insert(0, os.path.expanduser(_p))
    import trimesh  # noqa: E402
from PIL import Image  # noqa: E402


def load_mesh(path):
    scene = trimesh.load(path, force="scene")
    geoms = list(scene.geometry.values())
    print(f"geometries: {len(geoms)}")
    if len(geoms) == 1:
        return geoms[0]
    return trimesh.util.concatenate(geoms)


def stats(mesh, path):
    faces = np.asarray(mesh.faces)
    verts = np.asarray(mesh.vertices)
    tri = verts[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    try:
        comps = mesh.split(only_watertight=False)
        comp_faces = sorted((len(c.faces) for c in comps), reverse=True)
    except Exception as e:
        comp_faces = [f"split failed: {e}"]
    return {
        "file": path,
        "bytes": os.path.getsize(path),
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "bbox_min": [round(float(x), 4) for x in mesh.bounds[0]],
        "bbox_max": [round(float(x), 4) for x in mesh.bounds[1]],
        "bbox_extents": [round(float(x), 4) for x in mesh.extents],
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number),
        "volume": float(mesh.volume) if mesh.is_watertight else None,
        "degenerate_faces": int((area2 < 1e-12).sum()),
        "components": len(comp_faces) if isinstance(comp_faces[0], int) else comp_faces,
        "largest_components_faces": comp_faces[:5] if isinstance(comp_faces[0], int) else comp_faces,
        "has_uv": bool(getattr(mesh.visual, "uv", None) is not None),
        "visual_kind": type(mesh.visual).__name__,
    }


def texture_and_uv(mesh):
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    mat = getattr(visual, "material", None)
    tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if uv is not None and tex is not None:
        img = np.asarray(tex.convert("RGB"), dtype=np.float64) / 255.0
        return img, np.asarray(uv, dtype=np.float64)
    return None, None


def render(mesh, azimuth_deg, elevation_deg=10.0, size=900, up_axis=1):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    center = (verts.max(0) + verts.min(0)) / 2
    verts = (verts - center) * (2.0 / max(verts.max(0) - verts.min(0)))
    axes = [0, 1, 2]
    axes.remove(up_axis)
    v = np.stack([verts[:, axes[0]], verts[:, up_axis], verts[:, axes[1]]], axis=1)
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    rv = v @ (rx @ ry).T
    tri = rv[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([0.4, 0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.62 + 0.38 * np.clip(normals @ light, 0, 1)
    # perspective project (camera at z=+3.4 looking to origin)
    cam = 3.4
    persp = cam / (cam - rv[:, 2])
    sx = (rv[:, 0] * persp / 1.12 * 0.5 + 0.5) * (size - 1)
    sy = (0.5 - rv[:, 1] * persp / 1.12 * 0.5) * (size - 1)
    st = np.stack([sx[faces], sy[faces]], axis=2)
    depth = tri[:, :, 2]
    tex, uv = texture_and_uv(mesh)
    tuv = uv[faces] if uv is not None else None
    th = tw = 0
    if tex is not None:
        th, tw = tex.shape[:2]
    vc = getattr(mesh.visual, "vertex_colors", None)
    vcol = None
    if tex is None and vc is not None and len(vc) == len(mesh.vertices):
        vcol = np.asarray(vc, dtype=np.float64)[:, :3][faces] / 255.0
    img = np.full((size, size, 3), 0.96)
    zbuf = np.full((size, size), -1e9)
    # backface cull via screen-space signed area when winding is
    # consistent; otherwise draw everything (z-buffer still correct).
    cull = bool(mesh.is_winding_consistent)
    for i in range(len(faces)):
        (x0, y0), (x1, y1), (x2, y2) = st[i]
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-9 or (cull and d > 0):
            continue
        minx = max(int(np.floor(min(x0, x1, x2))), 0)
        maxx = min(int(np.ceil(max(x0, x1, x2))), size - 1)
        miny = max(int(np.floor(min(y0, y1, y2))), 0)
        maxy = min(int(np.ceil(max(y0, y1, y2))), size - 1)
        if maxx < minx or maxy < miny:
            continue
        yy, xx = np.mgrid[miny:maxy + 1, minx:maxx + 1]
        a = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / d
        b = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / d
        g = 1 - a - b
        m = (a >= -0.001) & (b >= -0.001) & (g >= -0.001)
        if not m.any():
            continue
        z = a * depth[i, 0] + b * depth[i, 1] + g * depth[i, 2]
        sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        m &= z > sub
        if not m.any():
            continue
        if tex is not None:
            u = a * tuv[i, 0, 0] + b * tuv[i, 1, 0] + g * tuv[i, 2, 0]
            w = a * tuv[i, 0, 1] + b * tuv[i, 1, 1] + g * tuv[i, 2, 1]
            px = np.clip((u % 1.0) * (tw - 1), 0, tw - 1).astype(int)
            py = np.clip((1 - w % 1.0) * (th - 1), 0, th - 1).astype(int)
            col = tex[py, px] * shade[i]
        elif vcol is not None:
            col = (a[..., None] * vcol[i, 0] + b[..., None] * vcol[i, 1]
                   + g[..., None] * vcol[i, 2]) * shade[i]
        else:
            col = np.broadcast_to(
                np.array([0.82, 0.80, 0.78]) * shade[i], (maxy - miny + 1, maxx - minx + 1, 3))
        region = img[miny:maxy + 1, minx:maxx + 1]
        region[m] = col[m]
        img[miny:maxy + 1, minx:maxx + 1] = region
        sub[m] = z[m]
        zbuf[miny:maxy + 1, minx:maxx + 1] = sub
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


VIEWS = {"front": 0, "threequarter": 40, "side": 90, "back": 180}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--up-axis", type=int, default=1)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--views", default="front,threequarter,side,back",
                    help="comma list from front,threequarter,side,back")
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    mesh = load_mesh(args.glb)
    st = stats(mesh, args.glb)
    print(json.dumps(st, indent=2))
    with open(args.out_prefix + "_stats.json", "w") as f:
        json.dump(st, f, indent=2)
    if args.stats_only:
        return
    for name in args.views.split(","):
        img = render(mesh, VIEWS[name], size=args.size, up_axis=args.up_axis)
        p = f"{args.out_prefix}_{name}.png"
        img.save(p)
        print("wrote", p)


if __name__ == "__main__":
    main()
