"""FLUX 3 Image Klein generation on Colab T4 via ComfyUI API (VM-side).

Reads /content/gen_config.json:
  {"prompt": str (full scene caption - no prompt upsampler in this route),
   "seed": 42, "width": 1024, "height": 1024, "steps": 16, "cfg": 1.0,
   "out_name": "flux3_klein_out",
   "edit_image": "/content/ref.png" (optional; reference-image edit via
   ReferenceMultiLatent - deploy_media.py does not upload one, set manually)}

Writes /content/gen_status.json; PNG -> /content/<out_name>.png.
GREEN 2026-12-08: t2i 235-245 s/image, peak VRAM 11,809 MiB; edit
550-565 s/image, peak 8,801 MiB. Edit prompts must be forceful scene
descriptions - a polite "edit this photograph" instruction was largely
ignored (2/10), a full transformation description scored 9/10.
See docs/flux3-klein-deep-test.md.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

BASE = "http://127.0.0.1:8188"
CU = "/content/ComfyUI"
STATUS = "/content/gen_status.json"
CONFIG = "/content/gen_config.json"
ENCODER = "qwen3vl_4b_int8_convrot.safetensors"


def st(stage, **kw):
    open(STATUS, "w").write(json.dumps({"t": time.time(), "stage": stage, **kw}))
    print(json.dumps({"stage": stage, **kw}), flush=True)


def api(path, data=None, timeout=120):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ensure_server():
    try:
        info = api("/object_info", timeout=10)
        if "UnetLoaderGGUF" in info:
            return info
    except Exception:
        pass
    st("launch", msg="starting ComfyUI")
    log = open("/content/comfy.log", "a")
    subprocess.Popen(
        [sys.executable, os.path.join(CU, "main.py"),
         "--listen", "127.0.0.1", "--port", "8188",
         "--disable-auto-launch", "--lowvram"],
        stdout=log, stderr=subprocess.STDOUT, cwd=CU,
        start_new_session=True)
    deadline = time.time() + 600
    while time.time() < deadline:
        try:
            info = api("/object_info", timeout=10)
            if "UnetLoaderGGUF" in info:
                return info
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError("ComfyUI did not come up")


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = False
        self.peak_vram_mib = 0
        self.peak_ram_gb = 0.0

    def run(self):
        while not self.stop_flag:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout
                self.peak_vram_mib = max(self.peak_vram_mib,
                                         int(out.strip().splitlines()[0]))
            except Exception:
                pass
            try:
                mem = {}
                for line in open("/proc/meminfo"):
                    k, v = line.split(":")
                    mem[k] = int(v.split()[0])  # kB
                used = (mem["MemTotal"] - mem["MemAvailable"]) / 1e6
                self.peak_ram_gb = max(self.peak_ram_gb, round(used, 2))
            except Exception:
                pass
            time.sleep(2)


def build_workflow(cfg, info):
    p, nid = {}, [0]

    def add(class_type, inputs):
        nid[0] += 1
        p[str(nid[0])] = {"class_type": class_type, "inputs": inputs}
        return str(nid[0])

    unet = add("UnetLoaderGGUF",
               {"unet_name": "flux-3-image-klein-UD-Q4_K_XL.gguf"})
    clip = add("CLIPLoader", {"clip_name": ENCODER, "type": "flux3"})
    vae = add("VAELoader", {"vae_name": "flux2-vae.safetensors"})
    pos = add("CLIPTextEncode", {"text": cfg["prompt"], "clip": [clip, 0]})
    neg = add("ConditioningZeroOut", {"conditioning": [pos, 0]})
    w, h = cfg.get("width", 1024), cfg.get("height", 1024)
    latent_node = ("EmptyFlux2LatentImage" if "EmptyFlux2LatentImage" in info
                   else "EmptySD3LatentImage")
    latent = [add(latent_node, {"width": w, "height": h, "batch_size": 1}), 0]
    pos_ref, neg_ref = [pos, 0], [neg, 0]
    if cfg.get("edit_image"):
        ref_name = os.path.basename(cfg["edit_image"])
        shutil.copy(cfg["edit_image"], os.path.join(CU, "input", ref_name))
        img = add("LoadImage", {"image": ref_name})
        # ReferenceMultiLatent(positive, negative, vae, images.image0, ...)
        # -> (positive, negative, latent); fill widget inputs from defaults.
        spec = info["ReferenceMultiLatent"]["input"]
        inputs = {"positive": [pos, 0], "negative": [neg, 0],
                  "vae": [vae, 0], "images.image0": [img, 0],
                  "resolution": "resize", "resolution.megapixels": 1.0}
        for section in ("required", "optional"):
            for name, s in spec.get(section, {}).items():
                if name in inputs:
                    continue
                opts = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
                if "default" in opts:
                    inputs[name] = opts["default"]
                elif isinstance(s[0], list) and s[0]:
                    inputs[name] = s[0][0]
        rml = add("ReferenceMultiLatent", inputs)
        pos_ref, neg_ref, latent = [rml, 0], [rml, 1], [rml, 2]
    samp = add("KSampler",
               {"model": [unet, 0], "positive": pos_ref,
                "negative": neg_ref, "latent_image": latent,
                "seed": cfg.get("seed", 42), "steps": cfg.get("steps", 16),
                "cfg": cfg.get("cfg", 1.0), "sampler_name": "euler",
                "scheduler": "simple", "denoise": 1.0})
    dec = add("VAEDecode", {"samples": [samp, 0], "vae": [vae, 0]})
    add("SaveImage", {"images": [dec, 0],
                      "filename_prefix": cfg.get("out_name", "flux3_klein_out")})
    return p


try:
    cfg = json.load(open(CONFIG))
    if not cfg.get("prompt"):
        raise RuntimeError("gen_config.json missing 'prompt'")
    info = ensure_server()
    types = info["CLIPLoader"]["input"]["required"]["type"][0]
    if "flux3" not in types:
        raise RuntimeError(f"CLIPLoader has no flux3 type: {types}")
    sampler = Sampler()
    sampler.start()
    t0 = time.time()
    st("generating", prompt=cfg["prompt"][:120])
    resp = api("/prompt", {"prompt": build_workflow(cfg, info)})
    pid = resp["prompt_id"]
    deadline = time.time() + 1800
    out = None
    while time.time() < deadline:
        time.sleep(5)
        try:
            hst = api("/history/" + pid)
        except Exception:
            continue
        if pid in hst:
            out = hst[pid]
            break
    sampler.stop_flag = True
    secs = round(time.time() - t0, 1)
    if out is None:
        raise RuntimeError("generation timeout")
    status = out.get("status", {})
    if status.get("status_str") == "error":
        msgs = [m for m in status.get("messages", [])
                if m[0] == "execution_error"]
        raise RuntimeError(f"comfy error: {json.dumps(msgs)[:1500]}")
    png_rel = None
    for node_out in out.get("outputs", {}).values():
        for img in node_out.get("images", []):
            if img["filename"].endswith(".png"):
                png_rel = (img.get("subfolder", ""), img["filename"])
    if not png_rel:
        raise RuntimeError(f"no png in outputs: {json.dumps(out)[:800]}")
    src = os.path.join(CU, "output", png_rel[0], png_rel[1])
    dst = f"/content/{cfg.get('out_name', 'flux3_klein_out')}.png"
    shutil.copy(src, dst)
    st("done", ready=True, png=dst, size_b=os.path.getsize(dst),
       seconds=secs, peak_vram_mib=sampler.peak_vram_mib,
       peak_ram_gb=sampler.peak_ram_gb)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
