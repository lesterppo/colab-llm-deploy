# BrainToken Human + Brainμ-MCP — GREEN free Colab T4 (2026-12-25)

BAAI BrainToken (`baai-brain/braintoken-1221-human`, 785M, Apache-2.0) is a
cross-species neural tokenizer: EEG/iEEG/MEG/fNIRS/fMRI (human route) into
tokens of 8 codebook indices (8 × 4,096). Brainμ-MCP serves it to agents
(Claude Code / Codex / DeepSeek) over stdio MCP, 17 default tools.

## Proven on Tesla T4 15,360 MiB sm_75 (kyu008008, torch 2.14.1+cu130, py3.13)

- Install 17 s (pinned commits below), weights 3.139 GB FP32 safetensors
  download 35 s, load 16.8 s, VRAM after load 2.93 GiB, **peak 8.68 GiB**.
- Motor EEG (PhysioNet S001R03 excerpt, 64 ch × 1328 @160 Hz): 1,328 tokens,
  encode 0.55 s warm, decode ~5.4 s cold. Reconstruction **r = 0.9922**
  median channel (min 0.966), SNR 18.1 dB. Resting EEG r median 0.986.
- Compression on EEG is **21.3× vs float32** (12 B/token packed), 10.7× vs
  int16 ADC — the vendor 115:1 cannot come from EEG patches (8 ch × 8
  samples = 64 values/token); it must be a mixed/high-density archive figure.
- Same human weights, other modalities: MEG 306 ch → 3,250 tokens,
  recon r 0.782 (magnetometers); fNIRS 50 pairs → 266 tokens, r 0.927/0.912
  (HbO/HbR). MEG/fNIRS need `bt.GroupSignal` groups, not a plain array.
- Downstream eyes open/closed, unseen subjects 33–40 (64 windows):
  BrainToken mean/std decoder-feature ridge **67.2%** = raw alpha-bandpower
  ridge 67.2%; GRU head 61–66%; vendor `summarize()` ridge only 56.2%
  (feature design, not tokenizer). Random split 80–81% — subject
  generalization is the gap. Shuffled-label control 45.3%.
- MCP agent task GREEN: 17 tools, `server_status` cuda:0, event alignment
  counts [1,2,0] exact, `encode_neural` IDs identical to direct BrainToken
  (first token [2326,2546,74,2262,3316,1177,641,3610]), C3 selection
  0–500 ms post-cue = 10 tokens, coords [1,84–93], all 5 representations.

## Run (manual VM-side)

```bash
# on the Colab VM:
python3 run_battery.py     # install + weights + roundtrip/ablations/downstream
pip install 'mcp==2.3.0'   # WITH deps (see pitfall)
git clone --depth 1 https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp.git /content/brainmu-mcp
python3 mcp_task.py        # agent-over-MCP task
python3 run_phase2.py      # MEG/fNIRS + stronger heads
```

Scripts are the exact drivers that produced the GREEN run, except
`run_battery.py` installs brainmu-mcp with `--no-deps` (see pitfall 1).
Wrapper-as-a-whole was not re-run on a fresh box.

## Pitfalls

1. `pip install --no-deps <brainmu-mcp> mcp==2.3.0` applies `--no-deps` to
   both → `ModuleNotFoundError: mcp_types`. Install `mcp==2.3.0` separately
   with deps. Lean route works: brainmu-mcp `--no-deps` + `mcp` full;
   torchvision/timm/vision deps not needed for encode/select/align.
2. Inference is FP32 weights + internal autocast (TF32 off). Do not cast
   FP16 manually; peak 8.68 GiB already fits T4. Notebooks were validated
   by vendor on H100 capped 12 GiB — T4 works for EEG/MEG/fNIRS excerpts;
   fMRI full grid untested here.
3. Weights dir layout: MCP wants `<weights>/human/{config.json,
   model.safetensors}`; set `BRAINMU_WEIGHTS_DIR` + `BRAINTOKEN_WEIGHTS`
   to the parent, `BRAINMU_DEVICE=cuda:0`. One download serves both.
4. `decode(..., tiled=True)` for reconstruction; IDs are categorical —
   use `codebook_vectors(ids)` for distances, never raw ID arithmetic.
5. Downstream: use mean/std decoder features or GRU; the example
   `summarize()` log-ratio features underperform raw alpha on unseen
   subjects.

Pinned: braintoken `15ef1c0`, brainmu-mcp `c5e7aa5`, weights sha256
`46ee82ad…98e1b`. Monkey/mouse/behavior routes untested (each +2.6–3.1 GB).
