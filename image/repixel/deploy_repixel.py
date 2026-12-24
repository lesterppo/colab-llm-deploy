#!/usr/bin/env python3
"""RePixel v0.5.0 on free Colab T4: install CLI + 8 models, GPU via crafted Vulkan ICD.
Proven 2026-12-24 (Tesla T4 15GB, 2 vCPU, 12GB RAM). Fine detail/dust/colorize are
refused on Linux upstream; general/art run CPU by design, the rest Burn/wgpu-Vulkan.
Pitfall: ICD must point at libEGL_nvidia.so.0 (libGLX_nvidia is rejected by the loader
and Burn then silently computes on CPU while status says 'graphics card' — verify VRAM)."""
import subprocess, os, pathlib, urllib.request, hashlib, sys
W = pathlib.Path("/content/repixel"); W.mkdir(exist_ok=True); (W/"home").mkdir(exist_ok=True)
base = "https://github.com/juansebsol/re-pixel/releases/download/v0.5.0/"
for f in ["RePixel-0.5.0-linux-x86_64.tar.gz", "SHA256SUMS.txt"]:
    if not (W/f).exists(): urllib.request.urlretrieve(base+f, W/f)
sha = hashlib.sha256((W/"RePixel-0.5.0-linux-x86_64.tar.gz").read_bytes()).hexdigest()
assert sha in (W/"SHA256SUMS.txt").read_text(), "SHA256 mismatch"
subprocess.run(f"cd {W} && mkdir -p app && tar xzf RePixel-0.5.0-linux-x86_64.tar.gz -C app", shell=True, check=True)
CLI = str(W/"app/RePixel-0.5.0-linux-x86_64/bin/repixel-cli")
(W/"nvidia_icd.json").write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.3.0"}}')
ENV = dict(os.environ, REPIXEL_CONFIG_DIR="", CRAFT_AI_DIR=str(W/"craft-ai"), HOME=str(W/"home"),
           VK_ICD_FILENAMES=str(W/"nvidia_icd.json"), VK_DRIVER_FILES=str(W/"nvidia_icd.json"),
           LD_LIBRARY_PATH="/usr/lib64-nvidia")
for m in ["general","art","web-photo","text","compression","photo-faster","photo"]:
    subprocess.run([CLI,"models","download",m], check=True, env=ENV)
subprocess.run([CLI,"models","download","faces","--accept-terms"], check=True, env=ENV)
print(subprocess.run([CLI,"--json","models","status"], capture_output=True, text=True, env=ENV).stdout)
print("REPIXEL_READY", CLI)
print("env for later calls: VK_ICD_FILENAMES=%s VK_DRIVER_FILES=%s LD_LIBRARY_PATH=/usr/lib64-nvidia REPIXEL_CONFIG_DIR= CRAFT_AI_DIR=%s" % (W/"nvidia_icd.json", W/"nvidia_icd.json", W/"craft-ai"))
