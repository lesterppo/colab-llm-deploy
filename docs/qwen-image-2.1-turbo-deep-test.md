# Leg 4 — Qwen-Image-2.1-Turbo GGUF Q6_K via stable-diffusion.cpp (RETRY)

## Verdict: GREEN (free Colab T4)

Retry of the 2026-12-28 first attempt (BLOCKED-capacity/infra, account collision).
This run provisioned on the **first** attempt, ran the full 9-item battery, all rc=0,
all 9 PNGs pulled locally and sha256-matched against the box before teardown.

## Licence
Qwen Research Licence — **NON-COMMERCIAL ONLY**. State plainly in any recipe/catalog use.

## Approval note
Peter approved the batch 2026-12-28 14:37 HKT and at 14:39 HKT, plain words:
"any leg that hits an execution-risk flag is approved by me. Do not block".
No execution-risk flag fired on this retry; nothing was blocked.

## Hardware / setup (measured)
- Account cyc236ha, session `qwen-leg4`, isolated registry `sessions.json` (now `{}`).
  Every colab.py call via `~/workspace/first-batch-20261208/colab_locked.sh cyc236ha <registry> …`.
  No `recover` run, no other session touched, active account NOT restored (parent does).
- Tesla T4, 15360 MiB, compute_cap 7.5, driver 580.82.07; RAM 12 GB; disk 113G;
  nvcc CUDA 13.0; cmake 3.31.10; gcc 13.3.0; 2 CPUs.
- sd.cpp: **prebuilt** release `master-1352-400a530` (published 2026-12-27T17:04:22Z),
  asset `sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip` (1,110,108,899 B).
  No source build needed. All needed flags present: `--diffusion-model --vae --llm
  --llm_vision --sigmas --steps --cfg-scale --sampling-method --diffusion-fa
  --vae-tiling --ref-image/-r --offload-to-cpu --auto-fit`.
- Weights (parallel-range, HEAD size-verified; m9ter1a primary, no fallback needed):
  | file | source | bytes | dl_s |
  |---|---|---|---|
  | denoiser.gguf | m9ter1a/Qwen-Image-2.1-Turbo-GGUF `qwen-image-2.1-turbo-Q6_K.gguf` | 5,951,789,856 | 29.8 |
  | llm.gguf | unsloth/Qwen3-VL-8B-Instruct-GGUF `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` | 5,148,699,488 | 28.2 |
  | mmproj.gguf | unsloth/Qwen3-VL-8B-Instruct-GGUF `mmproj-F16.gguf` | 1,159,030,336 | 6.2 |
  | vae.safetensors | Comfy-Org/Qwen-Image-2.1 `vae/qwen_image_2.1_vae_bf16.safetensors` | 675,509,688 | 2.5 |
- Total setup (hw → ready): **93.2 s**.

## Generation config (all items)
`sd-cli --diffusion-model denoiser.gguf --vae vae.safetensors --llm llm.gguf
--steps 8 --cfg-scale 1.0 --sampling-method euler --diffusion-fa
--sigmas 1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0`
(item 09 ablation = same but NO `--sigmas`, sd.cpp default schedule;
item 07 edit adds `--llm_vision mmproj.gguf --ref-image 01_tram_en.png`;
item 08 adds `--vae-tiling` at 2048×2048.)
Each item is a separate cold `sd-cli` process (weights reload every image).
Peak VRAM = 1 s `nvidia-smi` sampler. Grading = visual exact readback of the
pulled PNGs locally (viewed each image; alpha via PIL band/extrema check).

## Battery results (9/9 rc=0)
| id | seed | size | sec (cold) | peak VRAM MiB | grade |
|---|---|---|---|---|---|
| 01_tram_en | 42 | 1024² | 84.4 | 10,033 | PASS — red double-decker HK tram, dusk, photorealistic; incidental signage gibberish |
| 02_text_zh | 43 | 1024² | 87.0 | 10,051 | PASS EXACT — main sign reads 香港茶餐廳, 5/5 繁體 correct, bold black on white |
| 03_text_mixed | 44 | 1024² | 88.2 | 10,047 | PASS EXACT — "MUSE CAFÉ 繆斯咖啡" incl. É accent, all 4 CJK correct |
| 04_counting | 45 | 1024² | 91.1 | 10,033 | PASS — exactly five green apples, top view |
| 05_spatial | 46 | 1024² | 90.0 | 10,033 | PASS — blue cube left of yellow sphere |
| 06_transparent | 47 | 1024² | 90.1 | 10,087 | PASS — real alpha: RGBA, alpha extrema 0–255, corners alpha=0, clean red apple |
| 07_edit_green_tram | 42 | 1024² | 113.9 | 14,373 | PASS — main tram green, background red tram + composition/signage preserved; slight HDR oversaturation |
| 08_2k | 48 | 2048² | 363.5 | 12,961 | PASS — coherent 2K tram scene, no visible tiling seams |
| 09_ablation_wrong_schedule | 42 | 1024² | 90.8 | 10,033 | Coherent too — default schedule also yields a good tram (glossier/more HDR); turbo sigmas not required for coherence at 8 steps/CFG1 in sd.cpp, difference is look, not success/failure |

## Speed / VRAM summary
- 1024² txt2img cold CLI: **84.4–91.1 s/image (mean 88.8 s, n=7)**, peak VRAM **~10.0–10.1 GB**.
- Edit 1024²: 113.9 s, peak **14,373 MiB** (close to the 15,360 MiB ceiling — the tightest leg).
- 2048²: 363.5 s, peak 12,961 MiB (VAE tiling on; VAE decode alone 49.2 s).
- Timing anatomy (item 01 log): encode_prompt 14.1 s (mostly 13.6 s LLM load),
  denoiser load 21.5 s inside step 1, steady step ~4.7–5.4 s/it at 1024²
  (~33.5 s/it at 2048², ~6.5 s/it edit), VAE decode 3.5 s at 1024².
  Derived (not measured): a resident server would be ~45–50 s/image at 1024².

## Samples (samples/, sha256 local == remote 9/9)
| file | bytes | sha256 |
|---|---|---|
| 01_tram_en.png | 2,643,261 | 7438ad5a4c1b7e70086661abb31da99687c1f56de103c19c9de6f130914d90dc |
| 02_text_zh.png | 2,376,893 | d0125af034503b833d8b6000339d39bbe31ed4c4f61c7369635e553ef790877d |
| 03_text_mixed.png | 1,879,627 | 739aff1d2807982ca24011f16eed5bd41c5d7464f6e95612c6f7d7500fed0720 |
| 04_counting.png | 1,892,116 | d437029c2ce24c18953883f744783f6ed22712f2696eabae416f47927df9d1ce |
| 05_spatial.png | 1,106,659 | 646bd02a5bc90522900e4a4f1f8c7b09008787e729eedfa9809c4db8bebd67b5 |
| 06_transparent.png | 1,297,591 | c4e7307fdc4851330a4e7b841102c7a74ae6182ef4355f7007825e8975adf000 |
| 07_edit_green_tram.png | 2,696,785 | b23d0610955654d32c1f837194507853f169f04187f4e3c2f2e9203df6999cff |
| 08_2k.png | 8,508,265 | bb2fe654d701e1260f1f73ff01fd14f1983065270e33ff19b5c8c6268ce392ae |
| 09_ablation_wrong_schedule.png | 2,825,445 | 625fd7c69e85436d8c972a08fe7349d212b049043156b8608a2e952f5da5063b |

Raw evidence in `results/`: gen_results.json, setup.json, sd.json, hw.json,
release.json, sd_help.txt, per-item sd-cli logs (`results/out/*.log`), logs.tgz.

## Teardown proof
`stop -s qwen-leg4` via wrapper → "Session 'qwen-leg4' stopped." (rc=0);
registry `sessions.json` = `{}`; `sessions` → "No active sessions found on server."
No recipes landed, no catalog touched, active account not restored (parent does).

## Gaps / caveats
- Licence NON-COMMERCIAL ONLY (Qwen Research Licence) — recipe must carry this.
- Single seed per item; text exactness proven on 2 prompts, not a rate.
- Incidental/background text is gibberish (tram signage, small posters) even though
  prompted main-sign text is exact.
- All outputs are RGBA; non-transparent items have alpha minima 133–253 (near-opaque,
  not exactly 255) — flatten if a downstream tool assumes opaque RGB.
- Edit peak 14,373 MiB leaves <1 GB headroom on T4; larger ref/multiple refs untested.
- Cold-CLI timing includes full weight reload per image; resident-server speed is
  a derived estimate only. sd-server mode untested.
- DogukanUrker fallback denoiser not needed/tested. Non-T4 / source-build route untested
  (prebuilt cuda12 zip worked as-is).
