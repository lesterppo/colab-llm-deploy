#!/bin/bash
# Hunyuan3D-2mv shape (2.0 repo) + Hunyuan3D-2.1 PBR paint hybrid setup
# on Colab T4 (py3.13). Pins/builds are the proven 2.1 sequence
# (colab-llm-deploy 3d/hunyuan3d-2.1/vm_setup.sh) plus the 2.0 clone.
set -x
export TORCH_CUDA_ARCH_LIST="7.5"
T0=$(date +%s)

if [ ! -d /content/hy3d2 ]; then
  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /content/hy3d2
  cd /content/hy3d2 && git checkout f8db63096c8282cb27354314d896feba5ba6ff8a
fi
if [ ! -d /content/hy3d21 ]; then
  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /content/hy3d21
  cd /content/hy3d21 && git checkout 82920d643c0dc2f7bfd7255f45f62d386edfe60c
fi

# transformers 5.x renames DINOv2 attention (conditioner mismatch);
# diffusers 0.43 needs hub>=1.32 vs transformers 4.x <1.0. Proven pair:
pip install -q 'transformers==4.57.3' 'diffusers==0.35.2' \
  trimesh pygltflib rembg onnxruntime omegaconf einops
pip install -q pymeshlab xatlas fast-simplification pybind11 pytorch-lightning

# 2.1 paint CUDA builds (sm_75)
cd /content/hy3d21/hy3dpaint/custom_rasterizer
pip install -q -e . --no-build-isolation
cd /content/hy3d21/hy3dpaint/DifferentiableRenderer
EXT=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
c++ -O3 -shared -std=c++17 -fPIC $(python3 -m pybind11 --includes) \
  mesh_inpaint_processor.cpp -o "mesh_inpaint_processor${EXT}"

python3 -c "import torch, custom_rasterizer; print('rasterizer OK')"
cd /content/hy3d21/hy3dpaint/DifferentiableRenderer
python3 -c "import mesh_inpaint_processor; print('painter OK')"
cd /content/hy3d2 && python3 -c "
import sys; sys.path.insert(0,'/content/hy3d2')
from hy3dgen.shapegen.preprocessors import MVImageProcessorV2
print('mv processor OK', MVImageProcessorV2().view2idx)"

T1=$(date +%s)
python3 - <<EOF
import json
json.dump({"stage": "setup_done", "ready": True, "setup_s": $T1 - $T0},
          open("/content/hy3dmv_setup_status.json", "w"))
EOF
echo SETUP_DONE
