#!/bin/bash
# Hunyuan3D-2.1 VM setup on Colab (T4, py3.13, torch 2.14+cu130 as shipped
# 2026-12-05). Proven sequence; see README.md for why each pin exists.
# Writes /content/hy3d_setup_status.json at the end.
set -x
export TORCH_CUDA_ARCH_LIST="7.5"
T0=$(date +%s)

# Official code (pinned commit proven 2026-12-05)
if [ ! -d /content/hy3d21 ]; then
  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /content/hy3d21
  cd /content/hy3d21 && git checkout 82920d643c0dc2f7bfd7255f45f62d386edfe60c
fi

# Shape deps. transformers/diffusers MUST be pinned down from Colab's
# shipped 5.24/0.43: transformers 5.x renamed DINOv2 attention modules
# (q_proj vs attention.query) so the shape conditioner state_dict fails,
# and diffusers 0.43 needs huggingface-hub>=1.32 while transformers 4.x
# needs <1.0. 4.57.3 + 0.35.2 is the proven pair.
pip install -q 'transformers==4.57.3' 'diffusers==0.35.2' \
  trimesh pygltflib rembg onnxruntime

# Paint deps. basicsr/realesrgan do NOT build on py3.13 (metadata
# generation fails, PyPI and git); paint_gen.py falls back to Lanczos 4x.
# bpy (Blender) has no py3.13 wheel; paint_gen.py stubs it + converts
# OBJ->GLB with trimesh.
pip install -q pymeshlab xatlas fast-simplification pybind11 pytorch-lightning

# custom_rasterizer CUDA extension (sm_75). Import needs torch loaded
# first (libc10), that is normal.
cd /content/hy3d21/hy3dpaint/custom_rasterizer
pip install -q -e . --no-build-isolation

# DifferentiableRenderer mesh inpaint painter. Upstream
# compile_mesh_painter.sh calls python3-config, absent on Colab;
# compile manually with sysconfig EXT_SUFFIX.
cd /content/hy3d21/hy3dpaint/DifferentiableRenderer
EXT=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
c++ -O3 -shared -std=c++17 -fPIC $(python3 -m pybind11 --includes) \
  mesh_inpaint_processor.cpp -o "mesh_inpaint_processor${EXT}"

python3 -c "import torch, custom_rasterizer; print('rasterizer OK')"
cd /content/hy3d21/hy3dpaint/DifferentiableRenderer
python3 -c "import mesh_inpaint_processor; print('painter OK')"

T1=$(date +%s)
python3 - <<EOF
import json
json.dump({"stage": "setup_done", "ready": True, "setup_s": $T1 - $T0},
          open("/content/hy3d_setup_status.json", "w"))
EOF
echo SETUP_DONE
