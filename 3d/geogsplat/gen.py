#!/usr/bin/env python3
"""GeoGSplat posed-views -> 3D Gaussians worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-19 (Comedy/GeoGSplat, Apache-2.0,
github comedy0913/GeoGSplat @ dee6bca). Reads /content/geogsplat_config.json:
{"example": "laughing_buddha", "precision": "fp16patch",
 "out": "/content/geogsplat_out", "export": true}
or {"inputs_npz": "/content/inputs.npz", ...} with images [V,3,256,256] 0..1,
intrinsics [V,4], camera_to_world [V,4,4] (+ optional render_* cameras).
Writes input-view + novel renders (PNG), PLY export (65,536 Gaussians),
and run.json (latency, VRAM, PSNR vs input views).

Load-bearing T4 route (pitfall 28):
- Vendor default BF16 OOMs the T4 (SDPA math path, no BF16 cores sm_75).
  Use precision "fp16patch" (fp32 Predictor + autocast(float16)
  monkeypatch; 3.41 s/scene, 2.70 GiB, PSNR ~fp32) or "fp32"
  (9.5 s/scene, 3.38 GiB). Never "bf16" on T4.
- PyTorch3D is NOT built: its sole use (knn_points) is replaced by the
  exact pure-torch stub in pytorch3d_stub/ (written to /content/stubs
  here if not uploaded alongside).
- gsplat==1.5.3 wheel JIT-compiles for sm_75 on FIRST render:
  692.7 s incl. first render on the 2-CPU free tier, cached per VM.
  Budget ~12 min before the first image; do not kill it as hung.
Wrapper assembled from the proven stage scripts, not re-run as wrapper.
"""
import json, math, os, pathlib, subprocess, sys, time
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
os.environ.setdefault("MAX_JOBS", "2")
CFG = json.load(open("/content/geogsplat_config.json")) \
    if os.path.exists("/content/geogsplat_config.json") else {}
OUT = pathlib.Path(CFG.get("out", "/content/geogsplat_out")); OUT.mkdir(parents=True, exist_ok=True)

def sh(cmd, env=None):
    e = dict(os.environ); e.update(env or {})
    subprocess.run(cmd, shell=True, check=True, env=e)

if not os.path.exists("/content/GeoGSplat/.git"):
    sh("cd /content && git clone https://github.com/comedy0913/GeoGSplat.git"
       " && git -C /content/GeoGSplat checkout dee6bca")
sh("pip install -q 'einops>=0.8,<0.9' 'plyfile>=1.1,<2' 'safetensors>=0.4,<1'"
   " 'iopath>=0.1.9' ninja huggingface_hub")
# knn stub: prefer uploaded pytorch3d_stub/ next to this file, else write it
here = pathlib.Path(__file__).resolve().parent
if (here / "pytorch3d_stub" / "pytorch3d").exists():
    sys.path.insert(0, str(here / "pytorch3d_stub"))
else:
    stub = pathlib.Path("/content/stubs/pytorch3d/ops"); stub.mkdir(parents=True, exist_ok=True)
    (stub.parent / "__init__.py").write_text("")
    src = here / "pytorch3d_stub" / "pytorch3d" / "ops" / "__init__.py"
    (stub / "__init__.py").write_text(src.read_text() if src.exists() else
        "import torch\nfrom collections import namedtuple\n"
        "_KNN=namedtuple('KNN',['dists','idx','knn'])\n"
        "def knn_points(p1,p2,lengths1=None,lengths2=None,K=1,return_nn=False,"
        "return_sorted=True,norm=2,version=-1):\n"
        "    od,oi,on=[],[],[]\n"
        "    for s in range(0,p1.shape[1],1024):\n"
        "        q=p1[:,s:s+1024]; d=torch.cdist(q.float(),p2.float())\n"
        "        d=d**2 if norm==2 else d\n"
        "        v,i=torch.topk(d,k=min(K,p2.shape[1]),dim=2,largest=False,sorted=return_sorted)\n"
        "        od.append(v); oi.append(i)\n"
        "        if return_nn:\n"
        "            B=p2.shape[0]; on.append(p2[torch.arange(B,device=p2.device)[:,None,None],i])\n"
        "    return _KNN(torch.cat(od,1),torch.cat(oi,1),torch.cat(on,1) if return_nn else None)\n")
    sys.path.insert(0, "/content/stubs")
sys.path.insert(0, "/content/GeoGSplat"); os.chdir("/content/GeoGSplat")
if not os.path.exists("checkpoints/geogsplat.safetensors"):
    sh("mkdir -p checkpoints && python3 -c \"from huggingface_hub import "
       "hf_hub_download; hf_hub_download('Comedy/GeoGSplat',"
       "'geogsplat.safetensors',local_dir='checkpoints')\"")
try:
    import gsplat  # noqa: F401
except ImportError:
    sh("pip install -q gsplat==1.5.3",
       env={"MAX_JOBS": "2", "TORCH_CUDA_ARCH_LIST": "7.5"})

import numpy as np, torch
from PIL import Image
from geogsplat import Predictor, load_example

def to_img(r):
    if isinstance(r, torch.Tensor):
        t = r.detach().float().cpu()
    elif isinstance(r, dict):
        t = next(to_img(r[k]) for k in
                 ("images", "rendered", "rgb", "renders", "image") if k in r)
        return t
    elif isinstance(r, (list, tuple)):
        return torch.stack([to_img(x) for x in r])
    else:
        raise TypeError(type(r))
    if t.dim() == 4 and t.shape[-1] == 3:
        t = t.permute(0, 3, 1, 2)
    return t.clamp(0, 1)

example = CFG.get("example", "laughing_buddha")
npz = CFG.get("inputs_npz", f"examples/{example}/inputs.npz")
z = np.load(npz)
images = torch.from_numpy(z["images"]); intr = torch.from_numpy(z["intrinsics"])
c2w = torch.from_numpy(z["camera_to_world"])
precision = CFG.get("precision", "fp16patch")
assert precision in ("fp16patch", "fp32"), "bf16 OOMs T4 - see pitfall 28"
model = Predictor("configs/geogsplat.json", "checkpoints/geogsplat.safetensors",
                  "cuda:0", "fp32")
if precision == "fp16patch":
    model.autocast = lambda: torch.autocast("cuda", dtype=torch.float16)
torch.cuda.reset_peak_memory_stats(); t = time.time()
with torch.no_grad():
    pred = model.predict(images, intr, c2w)
torch.cuda.synchronize(); predict_s = time.time() - t
t = time.time()  # first render on a fresh VM includes ~11.5 min gsplat JIT
with torch.no_grad():
    r_in = to_img(model.render(pred, c2w, intr))
    novel = None
    if "render_camera_to_world" in z.files:
        novel = to_img(model.render(
            pred, torch.from_numpy(z["render_camera_to_world"]),
            torch.from_numpy(z["render_intrinsics"])))
torch.cuda.synchronize(); render_s = time.time() - t
for i in range(r_in.shape[0]):
    Image.fromarray((r_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    ).save(OUT / f"render_{i:02d}.png")
if novel is not None:
    for i in range(novel.shape[0]):
        Image.fromarray((novel[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        ).save(OUT / f"novel_{i:02d}.png")
mse = float(((r_in - images.float().clamp(0, 1)) ** 2).mean())
res = {"example": example, "precision": precision,
       "gaussians": int(pred["gaussians"].shape[1]),
       "predict_s": round(predict_s, 3), "render_s_incl_possible_jit": round(render_s, 2),
       "psnr_input_views": round(-10 * math.log10(max(mse, 1e-12)), 3),
       "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
       "finite": bool(torch.isfinite(pred["gaussians"].float()).all())}
if CFG.get("export", True) and "inputs_npz" not in CFG:
    model.export(pred, load_example(f"examples/{example}"), str(OUT / "export"))
    res["export_files"] = [str(p) for p in (OUT / "export").rglob("*") if p.is_file()]
json.dump(res, open(OUT / "run.json", "w"), indent=1)
print(json.dumps(res, indent=1))
