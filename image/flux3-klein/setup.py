"""FLUX 3 Image Klein distilled setup on Colab T4 (VM-side, stage-gated).

ComfyUI v0.41.1 + ComfyUI-GGUF; Unsloth UD-Q4_K_XL transformer (3.93GB,
ungated), INT8 Qwen3-VL-4B encoder (4.859GB) + flux2 VAE (0.336GB) from the
ungated KoalaNation mirror (the BFL repo is gated). GREEN on free T4
2026-12-08: peak VRAM 11,809 MiB t2i / 8,801 MiB edit, 235-245 s/image t2i
at 1024x1024, 16 steps, CFG 1.0. See docs/flux3-klein-deep-test.md.

Writes /content/flux3_setup_status.json. Run via exec_detach (deploy_media.py
does this for `--model flux3-klein`).
"""
import json
import os
import shutil
import subprocess
import sys

STATUS = "/content/flux3_setup_status.json"
CU = "/content/ComfyUI"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def run(cmd, timeout=1800):
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, timeout=timeout)


try:
    st("clone", msg="cloning ComfyUI v0.41.1")
    if not os.path.isdir(CU):
        try:
            run(["git", "clone", "--depth", "1", "--branch", "v0.41.1",
                 "https://github.com/comfyanonymous/ComfyUI", CU], timeout=600)
        except subprocess.CalledProcessError:
            run(["git", "clone", "--depth", "1",
                 "https://github.com/comfyanonymous/ComfyUI", CU], timeout=600)

    st("pip", msg="installing requirements")
    run([sys.executable, "-m", "pip", "install", "-q",
         "-r", os.path.join(CU, "requirements.txt")], timeout=1500)
    run([sys.executable, "-m", "pip", "install", "-q",
         "gguf", "huggingface_hub[cli]", "safetensors"], timeout=900)

    st("node", msg="installing ComfyUI-GGUF")
    node = os.path.join(CU, "custom_nodes", "ComfyUI-GGUF")
    if not os.path.isdir(node):
        run(["git", "clone", "--depth", "1",
             "https://github.com/city96/ComfyUI-GGUF", node], timeout=600)

    dm = os.path.join(CU, "models", "diffusion_models")
    te = os.path.join(CU, "models", "text_encoders")
    vae_dir = os.path.join(CU, "models", "vae")
    for d in (dm, te, vae_dir):
        os.makedirs(d, exist_ok=True)

    st("dl_transformer", msg="unsloth UD-Q4_K_XL gguf 3.93GB")
    run(["hf", "download", "unsloth/flux-3-image-klein-GGUF",
         "flux-3-image-klein-UD-Q4_K_XL.gguf", "--local-dir", dm],
        timeout=1800)

    st("dl_encoder_vae", msg="KoalaNation mirror int8 encoder + vae")
    run(["hf", "download", "KoalaNation/FLUX-3-KLEIN-MODELS",
         "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
         "vae/flux2-vae.safetensors",
         "--local-dir", "/content/dl_mirror"], timeout=1800)
    shutil.move("/content/dl_mirror/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
                os.path.join(te, "qwen3vl_4b_int8_convrot.safetensors"))
    shutil.move("/content/dl_mirror/vae/flux2-vae.safetensors",
                os.path.join(vae_dir, "flux2-vae.safetensors"))

    files = {
        "transformer": os.path.join(dm, "flux-3-image-klein-UD-Q4_K_XL.gguf"),
        "encoder_int8": os.path.join(te, "qwen3vl_4b_int8_convrot.safetensors"),
        "vae": os.path.join(vae_dir, "flux2-vae.safetensors"),
    }
    missing = [k for k, p in files.items() if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"missing: {missing}")
    sizes = {k: round(os.path.getsize(p) / 1e9, 3) for k, p in files.items()}
    st("done", ready=True, files=files, sizes_gb=sizes)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
