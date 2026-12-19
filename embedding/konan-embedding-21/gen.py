#!/usr/bin/env python3
"""Konan-Embedding-21 multimodal embedding worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-19: sentence-transformers 5.7.0 /
transformers 5.24.1, FP16 + SDPA, peak VRAM 3,745 MiB (battery).
Reads /content/konan_config.json:
{"queries": ["..."], "documents": ["..."], "images": ["/content/page.png"],
 "dim": 2048, "out": "/content/konan_out.npz"}
Writes npz with query/document/image embeddings (L2-normalized, optionally
Matryoshka-truncated to dim and renormalized; 256-d was lossless on the
test corpus) plus a JSON sidecar with the query x document cosine matrix.

CRITICAL (pitfall 26): prompts are MANDATORY. Queries must encode with
prompt_name="query" ("query: ") and documents with prompt_name="document"
("passage: "); no-prompt cross-lingual R@1 collapses 1.000 -> 0.111.
Images encode with no prompt (proven route). FP16 NaNs at >=6k tokens:
chunk documents to <=4-5k tokens (this worker hard-fails above 5000
unless "allow_long": true; FP32 8k works but peaks 13,166 MiB).
Wrapper assembled from the proven battery driver, not re-run as wrapper.
"""
import json, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "sentence-transformers==5.7.0", "transformers==5.24.1"],
               check=True)
import numpy as np, torch
from PIL import Image
from sentence_transformers import SentenceTransformer

REV = "d4985ca05f528dcb2ca88b0294dba329d68c0b5f"
cfg = json.load(open("/content/konan_config.json"))
m = SentenceTransformer("konantech/Konan-Embedding-21", revision=REV,
                        device="cuda",
                        model_kwargs={"dtype": torch.float16,
                                      "attn_implementation": "sdpa"})
m.max_seq_length = 8192  # card default 32768; 8192 was the tested cap

def check_len(texts):
    for t in texts:
        n = len(m.tokenizer(t)["input_ids"])
        if n > 5000 and not cfg.get("allow_long"):
            raise SystemExit(f"document {n} tokens > 5000: FP16 NaNs >=6k; "
                             "chunk it or set allow_long (FP32 route)")

def trunc(e):
    dim = cfg.get("dim", 2048)
    e = np.asarray(e, dtype=np.float64)[:, :dim]
    return e / np.linalg.norm(e, axis=1, keepdims=True)

def enc_text(texts, prompt_name):
    check_len(texts)
    return trunc(m.encode(texts, prompt_name=prompt_name, batch_size=16,
                          normalize_embeddings=True, show_progress_bar=False))

arrays, meta = {}, {"revision": REV, "dim": cfg.get("dim", 2048)}
if cfg.get("queries"):
    arrays["queries"] = enc_text(cfg["queries"], "query")
if cfg.get("documents"):
    arrays["documents"] = enc_text(cfg["documents"], "document")
if cfg.get("images"):
    imgs = [Image.open(p).convert("RGB") for p in cfg["images"]]
    arrays["images"] = trunc(m.encode(imgs, batch_size=4,
                                      normalize_embeddings=True,
                                      show_progress_bar=False))
if "queries" in arrays and "documents" in arrays:
    meta["query_doc_cosine"] = (arrays["queries"] @ arrays["documents"].T).round(4).tolist()
meta["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 1048576)
out = cfg.get("out", "/content/konan_out.npz")
np.savez(out, **arrays)
json.dump(meta, open(out + ".json", "w"), indent=1)
print({k: v.shape for k, v in arrays.items()}, "peak MiB", meta["peak_vram_mib"])
