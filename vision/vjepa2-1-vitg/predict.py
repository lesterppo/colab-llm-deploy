"""V-JEPA 2.1 ViT-g/16 384 masked latent prediction on Colab T4 (VM-side).

GREEN 2026-12-15: predictor (55.4M, 24 layers, embed 384, 8 mask tokens)
loads strict-clean from the same checkpoint as embed.py; image-mode
(T=1) masked prediction works. Predicted-vs-true hierarchical-token
cosine: single 4x4-patch block 0.904, center 25% 0.871, half-image
0.82-0.87, random/checker 50% 0.91-0.92 (6 UCF101 frames; random
bank patch baseline 0.539, shuffled-position baseline ~0.71).
See docs/vjepa2-1-vitg-deep-test.md addendum.

Key API facts (from app/vjepa_2_1/{train.py,models/predictor.py}):
- Context tokens come from `encoder` (not target_encoder) with
  training=True -> hierarchical concat of layers 9/19/29/39,
  [B, N_ctx, 5632]. True/target tokens come from `target_encoder`,
  then per-1408-chunk F.layer_norm (the training target).
- Predictor input dim 5632 (predictor_embed Sequential 5632->1408->384),
  output [B, N_tgt, 5632], return_all_tokens=True (predict_all).
- Mask index tensors MUST be [B, N] (2-D); 1-D masks silently broadcast
  in RoPE and crash with a head-count size mismatch.
- mask_index=0 was best of the 8 mask tokens (1..7 identical, worse).
- mod="image" for T=1 input [B,3,1,384,384]; patch grid 24x24.
JEPA predicts embeddings, not pixels: decode via NN patch retrieval
against target-encoder tokens if pixels are needed.
"""
import sys
import numpy as np
sys.path.insert(0, "/content/vjepa2")
import torch
import torch.nn.functional as F

CKPT = "/content/vjepa2_1_vitg_384.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def norm_hier(h):
    return torch.cat([F.layer_norm(h[:, :, i*1408:(i+1)*1408], (1408,))
                      for i in range(4)], dim=2)


def load_all():
    """Return (encoder, target_encoder, predictor), FP16 CUDA eval."""
    from app.vjepa_2_1.models import vision_transformer as vt
    from app.vjepa_2_1.models.predictor import vit_predictor
    sd = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=False)

    def build_enc(key):
        esd = {k.replace("module.", "").replace("backbone.", ""): v
               for k, v in sd[key].items()}
        enc = vt.vit_giant_xformers(
            patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
            use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
            use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
        msg = enc.load_state_dict(esd, strict=False)
        assert not msg.missing_keys and not msg.unexpected_keys, (key, msg)
        return enc.half().cuda().eval()

    enc, tgt = build_enc("encoder"), build_enc("target_encoder")
    psd = {k.replace("module.", "").replace("backbone.", ""): v
           for k, v in sd["predictor"].items()}
    pred = vit_predictor(
        img_size=384, patch_size=16, num_frames=64, tubelet_size=2,
        embed_dim=1408, predictor_embed_dim=384, depth=24, num_heads=12,
        use_mask_tokens=True, num_mask_tokens=8, zero_init_mask_tokens=True,
        use_rope=True, uniform_power=True, wide_silu=True,
        return_all_tokens=True, modality_embedding=True,
        img_temporal_dim_size=1, interpolate_rope=True)
    msg = pred.load_state_dict(psd, strict=False)
    assert not msg.missing_keys and not msg.unexpected_keys, msg
    del sd, psd
    return enc, tgt, pred.half().cuda().eval()


def to_x(img_uint8_384):
    x = (img_uint8_384.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).cuda().half()


@torch.no_grad()
def true_tokens(tgt, img):
    with torch.autocast("cuda", dtype=torch.float16):
        return norm_hier(tgt(to_x(img), training=True).float())[0]  # [576,5632]


@torch.no_grad()
def predict_mask(enc, pred, img, mask_idx):
    """Predict hierarchical tokens at mask_idx patches (0..575, 24x24 grid).
    Returns (sorted_mask_idx, predicted [len,5632] fp32 CPU)."""
    my = np.sort(np.asarray(mask_idx))
    mx = np.setdiff1d(np.arange(576), my)
    with torch.autocast("cuda", dtype=torch.float16):
        z = enc(to_x(img), masks=[torch.tensor(mx).unsqueeze(0).cuda()],
                training=True)
        zp, _ = pred(z, [torch.tensor(mx).unsqueeze(0).cuda()],
                     [torch.tensor(my).unsqueeze(0).cuda()],
                     mod="image", mask_index=0)
    return my, zp[0].float().cpu()
