# Chronos-3-large deep test — 2026-12-18 (GREEN, free T4)

Amazon `amazon/chronos-3-large` (Apache 2.0), `chronos-forecasting==3.0.0`,
FP16, Tesla T4 15360 MiB cc7.5 (kyu008008). Load 31.4 s incl. 3.02 GB
download, 2.0 s cached; peak VRAM 3.10 GB; ~0.25 s/series ctx512 H21.
Worker: `forecast/chronos-3-large/gen.py` (manual, unwired).

## Critical pitfall: cross_learning leakage
`predict_df` defaults `cross_learning=True` (multivariate attention across
ids). Batching overlapping walk-forward windows leaks future into earlier
origins: first run NVDA H5 direction 0.894/pinball 0.294% (impossible);
honest single-id rerun 0.574/1.095%. Probe: same origin alone median-end
188.32, batched with later origin 183.95; `cross_learning=False` batched =
alone (max diff 0.0025). Always pass `cross_learning=False` for
independent series.

## Battery
Yahoo adjclose NVDA/QQQ/^HSI/BTC, walk-forward ctx512, origins from
2025-02-01 (post training-cutoff 2025-01-15, genuine OOS), H5/H21,
13 quantiles, vs naive random-walk + AR(1) baselines.

| series H | pinball% C/naive/AR1 | cov80 | cov90 | direction C/AR1 |
|---|---|---|---|---|
| NVDA 5 | 1.095/1.139/1.140 | .813 | .928 | .574/.574 |
| QQQ 5 | 0.504/0.517/0.514 | .851 | .923 | .596/.596 |
| HSI 5 | 0.536/0.518/0.512 | .885 | .966 | .426/.617 |
| BTC 5 | 0.849/0.852/0.844 | .872 | .939 | .435/.551 |
| NVDA 21 | 2.069/2.074/2.051 | .812 | .894 | .636/.636 |
| QQQ 21 | 0.919/0.933/0.923 | .807 | .887 | .591/.591 |
| HSI 21 | 1.038/0.979/0.966 | .816 | .903 | .500/.773 |
| BTC 21 | 1.784/1.687/1.715 | .833 | .914 | .406/.562 |

Intervals roughly calibrated; pinball ~ naive; direction weak (HSI/BTC
below coin-flip); median MAPE worse than naive at H21; costed H21
strategy (10 bps) no edge vs buy-hold on any series. Known-future
covariate probe: synthetic seasonal RMSE 7.92 -> 2.05 with promo
covariate, cov80 .82->.89. Verdict: strong uncertainty quantification,
no market-direction edge. Not trading advice.
