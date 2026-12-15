# Vision encoders on Colab

Frozen self-supervised vision/video encoders for embedding extraction
(not chat/generation — no `deploy.py` wiring; run the VM-side scripts
manually via `exec_detach` + status-file polling).

| Recipe | What it does | Result |
|---|---|---|
| [molmo3-4b](molmo3-4b/) | Ai2 Molmo3-4B spatial VLM batch worker (pointing/counting/segmentation/depth/chart QA) | GREEN 2026-12-08, 12/13 — see [../docs/molmo3-4b-deep-test.md](../docs/molmo3-4b-deep-test.md) |
| [vjepa2-1-vitg](vjepa2-1-vitg/) | Meta V-JEPA 2.1 ViT-g/16 384 (1.013B encoder, MIT): dense + pooled video embeddings from the official `target_encoder` checkpoint | GREEN 2026-12-15 free T4 — see [../docs/vjepa2-1-vitg-deep-test.md](../docs/vjepa2-1-vitg-deep-test.md). Load-bearing fixes in setup.py/embed.py: torch.hub base URL is broken upstream (localhost:8300), mmap-extract encoder from the 16.88 GB checkpoint (12 GB RAM), FP16, chunked fp32 tensors |

## Run (on a Colab T4 session)

```bash
# upload vision/vjepa2-1-vitg/{setup,embed}.py, then detached:
python3 /content/setup.py   # clone facebookresearch/vjepa2 + 16.88GB checkpoint
# write /content/embed_config.json {"videos": ["/content/clip.mp4"], "frames": 16}
python3 /content/embed.py   # -> /content/vjepa_embeddings.npz [N,1408]
```

Status files: `/content/vjepa_setup_status.json`,
`/content/vjepa_embed_status.json`.
