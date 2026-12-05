#!/usr/bin/env python3
"""Verify a GLB locally and render CPU preview PNGs (no GPU/OpenGL).

Renderer: face-centroid splats (2x2 px), depth-sorted painter's algorithm,
Lambert shading from face normals; samples the base-color texture via UVs
when the GLB is textured, else clay grey.
"""
import argparse, json, os, sys
import numpy as np

try:
    import trimesh  # noqa: E402
except ImportError:  # local pylibs fallback used in the proven run
    sys.path.insert(0, os.path.expanduser("~/workspace/hunyuan3d-21-test/work/pylibs"))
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
    # degenerate faces
    tri = verts[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    try:
        comps = mesh.split(only_watertight=False)
        comp_faces = sorted((len(c.faces) for c in comps), reverse=True)
    except Exception as e:
        comp_faces = [f"split failed: {e}"]
    out = {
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
    return out


def face_colors(mesh):
    """Per-face RGB float 0..1, or None for clay."""
    visual = mesh.visual
    uv = getattr(visual, "uv", None)
    mat = getattr(visual, "material", None)
    tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
    if uv is not None and tex is not None:
        img = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
        h, w = img.shape[:2]
        cuv = np.asarray(uv)[np.asarray(mesh.faces)].mean(axis=1)
        px = np.clip((cuv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
        py = np.clip((1.0 - (cuv[:, 1] % 1.0)) * (h - 1), 0, h - 1).astype(int)
        return img[py, px]
    vc = getattr(visual, "vertex_colors", None)
    if vc is not None and len(vc) == len(mesh.vertices):
        return np.asarray(vc, dtype=np.float32)[:, :3][np.asarray(mesh.faces)].mean(axis=1) / 255.0
    return None


def render(mesh, azimuth_deg, elevation_deg=12.0, size=900, up_axis=1):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    # normalize: center, scale to unit height along up axis
    center = (verts.max(0) + verts.min(0)) / 2
    verts = verts - center
    scale = 2.0 / max(verts.max(0) - verts.min(0))
    verts *= scale
    # map up_axis -> Y for camera math
    axes = [0, 1, 2]
    axes.remove(up_axis)
    v = np.stack([verts[:, axes[0]], verts[:, up_axis], verts[:, axes[1]]], axis=1)
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    # rotate around Y (azimuth), then X (elevation)
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
    rot = rx @ ry
    rv = v @ rot.T
    tri = rv[faces]
    centroids = tri.mean(axis=1)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nl = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nl, 1e-12)
    light = np.array([0.4, 0.7, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.52 + 0.48 * np.clip(normals @ light, 0, 1)
    base = face_colors(mesh)
    if base is None:
        colors = np.stack([shade * 0.82, shade * 0.80, shade * 0.78], axis=1)
    else:
        colors = base * (0.45 + 0.55 * shade[:, None])
    # perspective project (camera at z=+3.2 looking to origin)
    cam_z = 3.2
    persp = cam_z / (cam_z - centroids[:, 2])
    px = centroids[:, 0] * persp
    py = centroids[:, 1] * persp
    extent = 1.15
    ix = ((px / extent * 0.5 + 0.5) * (size - 1)).astype(int)
    iy = ((0.5 - py / extent * 0.5) * (size - 1)).astype(int)
    order = np.argsort(centroids[:, 2])  # far first, near overwrites
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    col8 = np.clip(colors * 255, 0, 255).astype(np.uint8)
    r = 1 if len(faces) > 150000 else 2
    offsets = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)]
    for dx, dy in offsets:
        xs = np.clip(ix[order] + dx, 0, size - 1)
        ys = np.clip(iy[order] + dy, 0, size - 1)
        img[ys, xs] = col8[order]
    return Image.fromarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--up-axis", type=int, default=1)
    args = ap.parse_args()
    mesh = load_mesh(args.glb)
    st = stats(mesh, args.glb)
    print(json.dumps(st, indent=2))
    with open(args.out_prefix + "_stats.json", "w") as f:
        json.dump(st, f, indent=2)
    for name, az in [("front", 0), ("threequarter", 40), ("side", 90), ("back", 180)]:
        img = render(mesh, az, up_axis=args.up_axis)
        p = f"{args.out_prefix}_{name}.png"
        img.save(p)
        print("wrote", p)


if __name__ == "__main__":
    main()
