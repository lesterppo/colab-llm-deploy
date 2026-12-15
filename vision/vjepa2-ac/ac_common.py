"""Shared loader for V-JEPA 2-AC (VM-side)."""
import sys, time
sys.path.insert(0, "/content/vjepa2")
sys.path.insert(0, "/content/vjepa2/notebooks")
import numpy as np
import torch, torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CKPT = "/content/vjepa2-ac-vitg.pt"
TOK = 256  # 16x16 patches at 256px

def clean(sd):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}

def load_all():
    from src.models import ac_predictor as acp, vision_transformer as vt
    t0 = time.time()
    sd = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=False)
    enc = vt.vit_giant_xformers(patch_size=16, img_size=(256, 256), num_frames=64,
        tubelet_size=2, use_sdpa=True, use_SiLU=False, wide_SiLU=True,
        uniform_power=False, use_rope=True)
    msg_e = enc.load_state_dict(clean(sd["encoder"]), strict=False)
    pred = acp.vit_ac_predictor(img_size=(256, 256), patch_size=16, num_frames=64,
        tubelet_size=2, embed_dim=enc.embed_dim)
    msg_p = pred.load_state_dict(clean(sd["predictor"]), strict=True)
    enc = enc.cuda().eval(); pred = pred.cuda().eval()
    info = {"load_secs": round(time.time() - t0, 1),
            "enc_missing": list(msg_e.missing_keys), "enc_unexpected": list(msg_e.unexpected_keys),
            "pred_missing": list(msg_p.missing_keys), "pred_unexpected": list(msg_p.unexpected_keys),
            "enc_params": sum(p.numel() for p in enc.parameters()),
            "pred_params": sum(p.numel() for p in pred.parameters()),
            "embed_dim": enc.embed_dim}
    del sd
    return enc, pred, info

@torch.no_grad()
def encode_frames(enc, frames):
    """frames uint8 [T,256,256,3] -> layer-normed tokens [T,256,1408] fp32 cuda.
    Per notebook forward_target: repeat frame over tubelet=2."""
    x = (frames.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2).unsqueeze(2).repeat(1, 1, 2, 1, 1).cuda()
    outs = []
    for i in range(0, len(x), 8):
        with torch.autocast("cuda", dtype=torch.float16):
            h = enc(x[i:i+8])
        outs.append(F.layer_norm(h.float(), (h.size(-1),)))
    return torch.cat(outs)  # [T,256,D]

@torch.no_grad()
def predict_next(pred, z_hist, actions, states):
    """z_hist [B,T,256,D], actions/states [B,T,7] -> next tokens [B,256,D] (ln)."""
    B, T = z_hist.shape[:2]
    with torch.autocast("cuda", dtype=torch.float16):
        out = pred(z_hist.flatten(1, 2), actions, states)
    nxt = out[:, -TOK:].float()
    return F.layer_norm(nxt, (nxt.size(-1),))

def cos(a, b):
    return float(F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0))

def l1(a, b):
    return float(torch.mean(torch.abs(a.float() - b.float())))
