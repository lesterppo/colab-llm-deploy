#!/usr/bin/env python3
"""Embed metallic+roughness into the textured GLB as a glTF PBR
metallicRoughnessTexture (G=roughness, B=metallic). Trimesh's OBJ->GLB
conversion keeps only the albedo map; upstream bpy conversion would keep
PBR but bpy has no py3.13 wheel on Colab."""
import argparse, io, os, sys
try:
    from pygltflib import GLTF2, Image as GLTFImage, Texture, TextureInfo, BufferView
except ImportError:
    # Local pylibs from the proven runs (path differs per run; the
    # 2.1-test copy no longer exists, the 2mv-test copy does).
    for _p in ("~/workspace/hunyuan3d-2mv-test/work/pylibs",
               "~/workspace/hunyuan3d-21-test/work/pylibs"):
        _p = os.path.expanduser(_p)
        if os.path.isdir(_p):
            sys.path.insert(0, _p)
    from pygltflib import GLTF2, Image as GLTFImage, Texture, TextureInfo, BufferView
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=".", help="dir containing textured.glb + textured_metallic.jpg + textured_roughness.jpg")
ap.add_argument("--out", default="", help="default <dir>/textured_pbr.glb")
args = ap.parse_args()
BASE = os.path.abspath(args.dir)
gltf = GLTF2().load(os.path.join(BASE, "textured.glb"))

metal = np.asarray(Image.open(os.path.join(BASE, "textured_metallic.jpg")).convert("L"))
rough = np.asarray(Image.open(os.path.join(BASE, "textured_roughness.jpg")).convert("L"))
print("metallic", metal.shape, "mean", round(float(metal.mean()), 1),
      "roughness", rough.shape, "mean", round(float(rough.mean()), 1))
mr = np.zeros((*metal.shape, 3), dtype=np.uint8)
mr[:, :, 1] = rough
mr[:, :, 2] = metal
buf = io.BytesIO()
Image.fromarray(mr).save(buf, format="JPEG", quality=92)
mr_bytes = buf.getvalue()

blob = gltf.binary_blob()
offset = len(blob)
pad = (4 - offset % 4) % 4
blob = blob + b"\x00" * pad
offset = len(blob)
gltf.set_binary_blob(blob + mr_bytes)
gltf.buffers[0].byteLength = offset + len(mr_bytes)
bv = BufferView(buffer=0, byteOffset=offset, byteLength=len(mr_bytes))
gltf.bufferViews.append(bv)
img = GLTFImage(mimeType="image/jpeg", bufferView=len(gltf.bufferViews) - 1,
                name="metallicRoughness")
gltf.images.append(img)
tex = Texture(source=len(gltf.images) - 1)
gltf.textures.append(tex)
mat = gltf.materials[0]
pbr = mat.pbrMetallicRoughness
pbr.metallicRoughnessTexture = TextureInfo(index=len(gltf.textures) - 1)
pbr.metallicFactor = 1.0
pbr.roughnessFactor = 1.0
pbr.baseColorFactor = [1.0, 1.0, 1.0, 1.0]
out = args.out or os.path.join(BASE, "textured_pbr.glb")
gltf.save(out)
print("wrote", out, os.path.getsize(out))
