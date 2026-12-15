# V-JEPA 2.1 ViT-g/16 384 deep test — 2026-12-15, free Colab T4

Verdict: **GREEN** (encoder embedding route), with an upstream
torch.hub bug and one honest caveat: on this easy UCF101 subset the
2.1 ViT-g does **not** beat V-JEPA 2 ViT-L on pooled-embedding
classification — both saturate, and 2.0-L is 5.5× faster. 2.1's
dense features are spatially coherent (PCA samples + coherence
metrics below); that, not pooled classification, is its selling point.

Model: Meta V-JEPA 2.1 ViT-g/16 @384 (facebookresearch/vjepa2 @
204698b, MIT), checkpoint `vjepa2_1_vitg_384.pt` (16,878,318,788 B).
Encoder 1,013,267,968 params, depth 40, embed_dim 1408, tubelet 2.
Recipe: [vision/vjepa2-1-vitg/](../vision/vjepa2-1-vitg/)
(setup.py + embed.py, manual VM-side scripts, no deploy.py wiring).
Session: free T4 (15,360 MiB, sm_75), torch 2.14.1+cu130, Python 3.13,
12 GB RAM. Evidence: `~/workspace/vjepa21-20261215/` (results.json,
extra_results.json, emb21.npz/emb20.npz, samples/pca_*.png).

## Load route (fixes are load-bearing)

1. **torch.hub is broken upstream**: `src/hub/backbones.py` ships
   `VJEPA_BASE_URL = "http://localhost:8300"` (testing leftover; the
   real `https://dl.fbaipublicfiles.com/vjepa2` line is commented
   out), so `torch.hub.load('facebookresearch/vjepa2',
   'vjepa2_1_vit_giant_384')` tries to download from localhost.
   Route used: clone repo for model code, wget checkpoint directly.
2. **Checkpoint is a full training state** (encoder + target_encoder
   1.013B each + predictor 55.4M + optimizer/scaler/epoch/loss).
   Whole-file `torch.load` into Colab's 12 GB RAM would OOM-kill.
   Route: `torch.load(..., mmap=True)`, extract `target_encoder`
   only (the hub entry's checkpoint_key for ViT-g), strict-clean load
   (0 missing / 0 unexpected), FP16 → GPU. Load 31–37 s,
   VRAM loaded 1,945 MiB. Predictor not loaded (not needed for
   embedding; masked-prediction/planning untested).
3. **FP16, stock SDPA**: torch 2.14's mem-efficient SDPA kernel runs
   on sm_75 at head_dim=64 — 64-frame/384px (18,432 tokens) peaks
   2,985 MiB, no score materialization, no chunked attention needed.
   (Contradicts media pitfall 12's torch-2.11 Wan finding; kernel
   availability is shape/dtype-dependent — measure, don't assume.)
4. **RAM trap (bit us live)**: first deep-test run was OOM-killed
   silently (no traceback) holding 250 float32 clip tensors
   ([3,16,384,384] fp32 = 28 MB/clip → 7.1 GB) + frame cache.
   Fix: decode+crop to uint8 first, convert/embed in chunks of 25.

## Smoke

| Input | Tokens | Peak VRAM | Token norm mean |
|---|---|---|---|
| 16f × 384² | 4,608 | 2,211 MiB | 76.1 |
| 32f × 384² | 9,216 | 2,469 MiB | 77.1 |
| 64f × 384² | 18,432 | 2,985 MiB | 78.3 |

Determinism: same 8 clips twice → max abs diff 0.0, cosine ≥
0.99999988. Pooled embedding norm 55.9 ± 2.8. Single-image mode
(T=1, `patch_embed_img` + modality embedding) works: [576, 1408]
tokens, pooled cosine vs same frame frozen-as-video 0.970.

## Representation quality — UCF101 subset

250 clips, 10 classes × 25 (Archery, BasketballDunk, Biking,
CliffDiving, HorseRiding, PlayingGuitar, PushUps, Rowing, Skiing,
Typing; full UCF101 zip via HF MichiganNLP/ucf-101, selective
unzip), 16 frames uniform-sampled, upstream eval preprocessing
(resize short side 438 → center crop 384 → ImageNet norm).
Group-aware split (UCF g01–g15 train 145 / g16+ test 105) so
same-scene groups don't leak. Chance = 10%.

- Collapse check: pairwise cosine mean 0.621 ± 0.100 (min 0.331,
  max 0.999), within-class 0.816 vs between-class 0.600, 0 dead
  dims. Not collapsed, but pooled embeddings live in a narrow cone
  (high mean cosine) — center/whiten before cosine retrieval at scale.
- kNN-1 LOO 99.2%, kNN-5 LOO 99.6%; kNN split 98.1% (k=1 and 5).
- Linear probe (logreg, standardized): **100%** test (105/105).
- Caveat: these 10 classes are scene-distinct; UCF101 saturates.
  This proves sane, separable embeddings, not SOTA action recognition.

## Temporal sensitivity (105 test clips, pooled cosine vs original)

| Transform | Pooled cos | Probe top-1 |
|---|---|---|
| shuffle frames | 0.970 | 100% |
| reverse | 0.978 | 100% |
| drop 50% (dup) | 0.942 | 100% |
| freeze 1 frame | 0.857 | 93.3% |
| shift 4 | 0.988 | 100% |

Mean-pooled embedding is largely order-insensitive (scene/appearance
dominated). Token-level (10 clips, aligned-position token cosine)
tells the real story: shuffle 0.718, reverse 0.696, freeze 0.640,
drop50 0.807 — temporal order lives in the tokens; pooling washes
it out. Use attentive/temporal pooling for order-sensitive tasks.

## Augmentation robustness (105 test clips)

Probe stays 100% under all: flip (cos 0.978), brightness +40
(0.996), color jitter (0.996), Gaussian noise σ=25 (0.980), blur
9×9 (0.995), 96×96 center occlusion (0.993), tight center-60% crop
(0.954). Very robust pooled features.

## Dense features (2.1 headline)

Patch-token PCA (3 clips pooled basis, top-3 PCs = 14.8/12.1/6.1%
variance): subject regions segment cleanly by color vs background
(archer, cyclist samples in evidence dir; busy basketball scene
less clean). Spatial coherence (1 clip): neighbor patch cosine
right 0.685 / down 0.723 vs distant random pairs 0.479;
temporal-next same-position 0.652. Dense tokens are locally smooth
and semantically grouped — consistent with the 2.1 dense-loss claim,
though no dense benchmark (depth/segmentation probe) was run.

## Throughput (median, warmup excluded)

| Config | s/clip | clips/s | Peak VRAM |
|---|---|---|---|
| 16f b1 FP16 | 1.116 | 0.90 | 2,211 MiB |
| 32f b1 FP16 | 3.239 | 0.31 | 2,469 MiB |
| 64f b1 FP16 | 9.321 | 0.11 | 2,985 MiB |
| 16f b2/b4/b8 FP16 | 2.312/4.661/9.747 | 0.87/0.86/0.82 | ≤4,015 MiB |
| 16f b1 FP32 | 4.656 | 0.21 | 4,327 MiB |

Compute-bound: batching doesn't help throughput on T4. FP16 is
4.2× FP32 with pooled cosine 0.9999996 vs FP32. Dataset embedding
(250 clips incl. decode) 340 s. Checkpoint download 103 s,
UCF101 zip 178 s on Colab bandwidth.

## Comparison: V-JEPA 2 ViT-L (HF facebook/vjepa2-vitl-fpc64-256)

Same 250 clips, 16f @256px, transformers AutoModel FP16,
326M params, load 11.8 s (incl. HF weights download;

| Metric | 2.1 ViT-g 384 | 2.0 ViT-L 256 |
|---|---|---|
| kNN-1 LOO / split | 99.2% / 98.1% | **100% / 100%** |
| Linear probe | 100% | 100% |
| Pairwise cos mean | 0.621 | 0.560 |
| Within − between margin | 0.216 | **0.278** |
| Freeze cos (lower=more temporal) | 0.857 | **0.779** |
| Shuffle / reverse cos | 0.970 / 0.978 | 0.967 / 0.970 |
| Latency 16f b1 | 1.116 s | **0.203 s** |

Honest read: for pooled action classification on easy data, 2.0
ViT-L is as good or better and much cheaper. 2.1 ViT-g's case is
dense features + 384px detail + image mode, unproven here beyond
PCA/coherence. A harder benchmark (SSv2-style temporal classes,
dense probes) would be needed to justify the 5.5× cost.

## Failure modes hit

- Upstream torch.hub localhost base URL (above).
- Silent RAM OOM-kill from fp32 clip tensor lists (above); fixed
  by uint8 cache + chunking, full battery then ran clean, 0 errors.
- No VRAM OOM at any tested shape (max 4,327 MiB FP32).
- Relative `--registry-file` path breaks colab.py download
  (dirname '' FileNotFound) — use absolute registry paths.

## Not tested

Action-conditioned planning
(2-AC is a different checkpoint), dense downstream probes
(depth/segmentation), SSv2/Kinetics-scale classification,
multi-view/TTA, INT8 quantization, serving/tunnel (batch worker only).


## Addendum 2026-12-15: predictor / masked latent prediction — GREEN

Predictor loaded strict-clean from the same checkpoint (55.4M params,
24 layers, predictor_embed_dim 384, 8 mask tokens, return_all_tokens)
and run in image mode (T=1, 384px, 24x24 patches) on free T4.
Recipe: `vision/vjepa2-1-vitg/predict.py`. API facts that bite:
context tokens come from `encoder` with `training=True` (hierarchical
layers 9/19/29/39 concat, 5632-d); true tokens from `target_encoder`
+ per-1408-chunk layer_norm; mask index tensors must be [B,N] 2-D
(1-D broadcasts in RoPE and crashes); mask_index=0 best of 8.

Predicted-vs-true cosine (6 UCF101 frames, Archery/Biking/CliffDiving/
HorseRiding/PlayingGuitar/Skiing): single 4x4-patch block 0.904,
center 25% 0.871, left/right/top/bottom half 0.82-0.87, random 50%
0.914, checkerboard 50% 0.922. Baselines: random patch-bank token
0.539, mean token 0.732, shuffled-position truth ~0.71. NN patch
retrieval decode (34,560-patch bank, source clip excluded) gives
semantically correct fills (grass/trees, horse body); true-token
decode ceiling NN cosine ~0.80. JEPA predicts embeddings, not
pixels — retrieval decode is a visualization, not generation.
Interactive demo built from these runs: latent inpainting HTML
(paint mask -> predicted embeddings -> NN patch decode).
