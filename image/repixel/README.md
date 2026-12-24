# RePixel (image upscaling/restoration) on free Colab T4

Proven 2026-12-24: v0.5.0 Linux x86_64 release, Tesla T4 15GB / 2 vCPU / 12GB RAM.
8/10 models run: general+art CPU (by design), photo/photo-faster/web-photo/text/faces/compression
GPU via Burn/wgpu-Vulkan. Fine detail (Kandinsky ImageSR), dust + colorize (FLUX.2-klein)
refused on Linux upstream (also 12GB < 16GB RAM gate).

Deploy: `python3 deploy_repixel.py` (~65s incl. 1.1GB models), then call repixel-cli with the
printed env. Batch many images per CLI call: Burn autotune repeats every process
(web-photo batch6 256x192->1024 = 32s; faces cold +~120s/process). Peak VRAM seen 4.0GB.

Pitfalls:
- Stock Colab has no Vulkan ICD. Craft one pointing at `/usr/lib64-nvidia/libEGL_nvidia.so.0`.
  `libGLX_nvidia.so.0` is rejected by the loader; Burn then silently computes on CPU while
  `models status` says "graphics card" (web-photo 128px: 227s CPU vs seconds GPU). Verify nvidia-smi.
- `--model photo-faster` invalid: use `--model photo --photo-version faster`.
- `--width` + `--height` together is a conflict (rc2); one dimension or `--scale`.
- v0.5.0 CLI lacks `--colorize` (added at HEAD b979bdd after the tag).
- Patched HEAD build (room.rs System::Other => Ok) installs fine-detail (8.1GB, 372s) but a
  256->1024 tile did not finish in 520s on T4; source build ~52min on 2 vCPU. Not a practical route.
- Quality: GAN SR trails Lanczos on PSNR (hallucinated texture); art model best fidelity on photos,
  denoise monotonic-good, compression repair >0% costs PSNR. Full numbers in the deep-test report.
