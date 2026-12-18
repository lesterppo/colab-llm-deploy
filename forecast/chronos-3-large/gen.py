#!/usr/bin/env python3
"""Chronos-3-large time-series forecasting worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-18. Reads /content/chronos_config.json:
{"csv":"/content/series.csv","horizon":21,"context":512,"out":"/content/forecast.json"}
CSV needs date,close columns (one series). Writes quantile forecast JSON.

CRITICAL: predict_df defaults cross_learning=True - batched ids attend to
each other, leaking future data into earlier walk-forward origins. This
worker always passes cross_learning=False. See README.md / pitfall 21.
"""
import json, os, subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q",
                "chronos-forecasting==3.0.0","pandas[pyarrow]"],check=True)
import numpy as np, pandas as pd, torch
from chronos import Chronos3Pipeline
cfg=json.load(open("/content/chronos_config.json")) if os.path.exists("/content/chronos_config.json") else {}
H=cfg.get("horizon",21); CTX=cfg.get("context",512)
QS=[0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99]
df=pd.read_csv(cfg.get("csv","/content/series.csv"),parse_dates=["date"]).dropna(subset=["close"])
vals=df.close.to_numpy(float)[-CTX:]
ctx=pd.DataFrame({"id":"series","timestamp":pd.date_range("2020-01-01",periods=len(vals),freq="D"),"target":vals})
pipe=Chronos3Pipeline.from_pretrained("amazon/chronos-3-large",device_map="cuda",torch_dtype=torch.float16)
pred=pipe.predict_df(ctx,prediction_length=H,quantile_levels=QS,id_column="id",
                     timestamp_column="timestamp",target="target",cross_learning=False)
qcols=[c for c in pred.columns if str(c) in [str(q) for q in QS] or
       (str(c).replace(".","",1).isdigit() and float(c) in QS)]
out={"spot":float(vals[-1]),"horizon":H,"quantiles":QS,
     "forecast":pred.sort_values("timestamp")[qcols].to_numpy(float).tolist(),
     "peak_vram_mib":round(torch.cuda.max_memory_allocated()/1048576)}
json.dump(out,open(cfg.get("out","/content/forecast.json"),"w"),indent=1)
print("median endpoint",out["forecast"][-1][QS.index(0.5)],"peak MiB",out["peak_vram_mib"])
