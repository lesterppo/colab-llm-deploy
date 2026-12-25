#!/usr/bin/env python3
import asyncio, json, os, sys
from pathlib import Path
OUT = Path("/content/bt_out")
os.environ.update(BRAINMU_WEIGHTS_DIR="/content/weights", BRAINTOKEN_WEIGHTS="/content/weights",
                  BRAINMU_DEVICE="cuda:0")
sys.path.insert(0, "/content/brainmu-mcp/examples")
from _client import call, session
R = {}
def bank(n, d):
    R[n] = d; (OUT/"results_rosetta2.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[rosetta2 {n}] {json.dumps(d, default=str)[:1200]}", flush=True)
async def main():
    async with session() as client:
        res = await call(client, "search_brainrosetta_datasets", query="EEG")
        ds = res.get("datasets", [])
        open_ds = [d for d in ds if d.get("access") == "Open Access"]
        bank("open_access_in_first20", {"n": len(open_ds), "uris": [d["uri_name"] for d in open_ds]})
        best = None
        for d in open_ds[:6]:
            det = await call(client, "search_brainrosetta_datasets", uri_name=d["uri_name"])
            dd = (det.get("datasets") or [{}])[0]
            bank(f"detail_{d['uri_name'][:40]}", {k: dd.get(k) for k in
                 ("uri_name","access","data_ready","license","modality","reported_bytes")})
            if dd.get("data_ready") and dd.get("reported_bytes"):
                if best is None or dd["reported_bytes"] < best["reported_bytes"]:
                    best = dd
        if best:
            bank("smallest_open_ready", {k: best.get(k) for k in ("uri_name","reported_bytes","license","modality")})
            try:
                dl = await call(client, "download_brainrosetta_dataset", uri_name=best["uri_name"],
                                output_dir="/content/bt_out/rosetta_dl2")
                bank("download", dl)
            except Exception as e:
                bank("download_blocked", {"error": str(e)[:1000]})
    print("ROSETTA2_DONE", flush=True)
asyncio.run(main())
