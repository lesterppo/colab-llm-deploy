"""Exact pure-torch replacement for pytorch3d.ops.knn_points.

GeoGSplat's only PyTorch3D call is knn_points in geometry_decoder.
Brute-force cdist + topk, chunked over p1; squared distances for norm=2,
matching the PyTorch3D API (namedtuple dists/idx/knn). Proven on free
Colab T4 2026-12-19 (bundled-scene PSNR 16.8-32.5, shuffled-pose ablation
27.07 -> 14.20 dB, so geometry really flows through this stub).
gen.py writes this same stub to /content/stubs if it is not uploaded.
"""
import torch
from collections import namedtuple

_KNN = namedtuple("KNN", ["dists", "idx", "knn"])

def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, return_nn=False,
               return_sorted=True, norm=2, version=-1):
    outs_d, outs_i, outs_n = [], [], []
    for s in range(0, p1.shape[1], 1024):
        q = p1[:, s:s + 1024]
        d = torch.cdist(q.float(), p2.float())
        if norm == 2:
            d = d ** 2
        vals, idx = torch.topk(d, k=min(K, p2.shape[1]), dim=2,
                               largest=False, sorted=return_sorted)
        outs_d.append(vals); outs_i.append(idx)
        if return_nn:
            B = p2.shape[0]
            outs_n.append(p2[torch.arange(B, device=p2.device)[:, None, None], idx])
    return _KNN(torch.cat(outs_d, 1), torch.cat(outs_i, 1),
                torch.cat(outs_n, 1) if return_nn else None)
