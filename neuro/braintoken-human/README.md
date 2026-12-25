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

## All routes + BrainRosetta + training (2026-12-25, second run)

- Monkey (96 electrodes): spike 300 tokens, iEEG 3,000 tokens recon
  r=0.9926. Mouse calcium (90 cells): 720 tokens, dF/F r=0.9990.
  Behavior: running speed / pupil 113 tokens each, r=0.99995/0.99997.
  All four weights total 11.74 GB; peak VRAM still 8.68 GiB (one route
  resident at a time).
- BrainRosetta via MCP: catalog_total=112 (press said 253), EEG search
  total=110, 16/20 Open Access in first page; smallest open-ready checked
  42.6 MB ADHD EEG CC BY 4.0. Download is auth-gated even for Open
  Access: needs BrainRosetta AK/SK login (`brainrosetta-downloader`),
  keys never via chat/tool inputs. Search/detail work unauthenticated.
- Training on the cross-species token corpus (~60k tokens, 9 sources):
  - Discrete next-token transformer (12.65M/8.46M): **negative at this
    scale** — held-out PPL ~3,577 ≈ unigram, top1 0.20% vs copy-prev
    1.06%; best val at step 100 then memorization (train top1 98.8%
    after 98 epochs in the unregularized run). FP16 autocast + -inf
    mask diverges (loss 8.4->16.1); train FP32 with boolean mask.
    Codebook entropy ~10 bits/book needs BrainRosetta-scale data.
  - Continuous codevec forecasting (1.37M residual transformer):
    **test R2=0.235 vs persistence -0.553**; human resting 0.266,
    motor 0.133, MEG 0.034, monkey/mouse/fNIRS negative but far above
    persistence. Val MSE still improving at 3,000 steps.
  - Classification head MLP on decoder mean/std feats: subject-group
    5-fold CV **74.5%** vs ridge 69.1% (eyes open/closed).
- Drivers: driver3.py (routes+corpus), driver_rosetta*.py,
  driver_train.py (FP16 diverge + MLP), driver_train3.py (NTP early
  stop), driver_train4.py (codevec forecasting).

## BrainAgent exploration (2026-12-25)
Deployed brain as agent tool server (brain_server.py, bearer-auth HTTP on
Colab): tools list_cases/token_stats/reference_profiles/qc_recon/
classify_eyes/channel_bandpower/segment_stats/submit_answer/grade.
Muse drove 13 shuffled blinded cases (eyes/QC/species/motor/anomaly):
11/13 graded, 12/13 evidence-correct (motor label bug), 1 miss =
MLP p_closed=0.032 vs alpha ratio highest; cross-check disagreeing tools.
trycloudflare tunnel blocked by Muse VM egress; tool calls rode the
Colab console channel (tool.py). brain_agent.py = DeepSeek-planner variant.

## Closed-loop BrainAgent (2026-12-25)
brain_loop_server.py: QC gate loop + binary-switch BCI loop, Muse drives.
QC 12 windows: accepted 7/7 good (5 clean + 2 dropout repaired r=0.998),
0 clean rejected, 0 bad accepted; artifact/noise repairs checked then
rejected. BCI 10 targets: 10/10 hits, 18 steps, 8 repeat-windows
(active sensing on MLP/alpha disagreement or cue mismatch; single-shot
MLP first-window would be 6/10). Caveat: cue target visible to agent,
repeat-until-match inflates hit rate vs true asynchronous BCI.
