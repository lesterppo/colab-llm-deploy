# Chronos-3-large — time-series forecasting worker (batch, not served)

Amazon `amazon/chronos-3-large` (Apache 2.0): 1.5B zero-shot probabilistic
forecaster, 103 quantiles, multivariate + known-future covariates.
**GREEN on free T4 2026-12-18** (kyu008008). Manual VM-side worker, not
wired into deploy.py. Deep test: [docs/chronos-3-large-deep-test.md](../../docs/chronos-3-large-deep-test.md).

## Run it
Upload `gen.py` + a `date,close` CSV + optional `/content/chronos_config.json`
(`{"csv":...,"horizon":21,"context":512}`), exec_detach, read forecast JSON.

## Load-bearing rules
- `chronos-forecasting==3.0.0`, FP16 (`device_map="cuda", torch_dtype=float16`).
  Load 31.4 s incl. 3.02 GB download (2.0 s cached), **peak VRAM 3.10 GB**,
  ~0.25 s/series (ctx512 H21), 0.20 s ctx2048.
- **CRITICAL (pitfall 21): `predict_df` defaults `cross_learning=True`** —
  all ids in one call attend to each other. Batching overlapping
  walk-forward windows leaks future into earlier origins (fake NVDA H5
  direction 0.894 vs honest 0.574). Always `cross_learning=False` for
  independent series/backtests.

## Measured (2026-12-18, post-cutoff OOS origins from 2025-02-01)
NVDA/QQQ/^HSI/BTC, H5/H21 vs naive random-walk + AR(1): intervals roughly
calibrated (cov80 0.81-0.89, cov90 0.89-0.97), pinball ~ naive (marginally
better NVDA/QQQ, worse HSI/BTC H21), direction weak 0.41-0.64 (HSI/BTC
below coin-flip), median MAPE worse than naive at H21, costed strategy
no edge vs buy-hold. Known-future covariate: synthetic seasonal RMSE
7.92 -> 2.05. Good uncertainty quantification; **not a direction/trading
signal**.
