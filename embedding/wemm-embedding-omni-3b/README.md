# WeMM-Embedding-Omni-3B — omni embedding worker (batch, not served)

`tencent/WeMM-Embedding-Omni-3B` (Apache-2.0): text/image/audio/video
embeddings in one 2048-d space. **GREEN on free T4 2026-12-25**
(kyu008008). Manual VM-side worker, not wired into deploy.py.

## Run it
Upload `gen.py` + media + `/content/wemm_embed_config.json`
(`{"texts":[...],"images":[...],"videos":[...],"audios":[...],"out":...}`),
exec_detach, read the `.npz` + `.npz.json` cosine sidecar.

## Load-bearing rules
- **`transformers==5.11.0` exact, `trust_remote_code=True`, SDPA**
  (pitfall 38). Vendor `torchcodec==0.10.0` pin is ABI-broken on Colab
  torch 2.14.1 — install **latest torchcodec** (1.0.0+cu132 verified).
- **Audio is BF16-only**: FP16 load crashes in the whisper Q-Former
  (LayerNorm expected Half, found BFloat16). Text/image/video run FP16
  (peak VRAM **6.67 GB**, load 24.3 s); audio leg BF16 peak **7.06 GB**,
  ~1.52 s/clip (no BF16 tensor cores on sm_75). gen.py auto-picks BF16
  when the config contains audios.
- Sequential embedding only — batched text errored
  (`ValueError: supply original text/token IDs`). Text ~4.87 items/s,
  image docs 3.91/s, video docs 3.36/s sequential.
- FP16 vs BF16 cosine agreement 0.9999 text / 0.9985 image — FP16 is
  safe for non-audio modalities.

## Measured (2026-12-25, synthetic media, exact ground truth)
Retrieval **R@1 1.000 all directions**: textEN/ZH->image, image->text,
textEN->textZH (n=32), text->video (n=16), text<->audio espeak speech
BF16 (n=32). Ablations clean: shuffled labels R@1 0.000, blank image /
silence similarities well below true pairs. Sets are small/easy
(ceiling) — vendor MMEB-v3 **61.8 is vendor-labelled, not reproduced**.
Gaps: real photos/documents/speech, Cantonese audio, video-with-audio,
Matryoshka truncation, FP8/GGUF untested. Wrapper assembled from the
proven battery driver, not re-run as wrapper.
