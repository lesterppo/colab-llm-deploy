#!/usr/bin/env python3
"""BrainRosetta via MCP: catalog search, smallest open dataset, download attempt."""
import asyncio, json, os, sys, time
from pathlib import Path
OUT = Path("/content/bt_out"); OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(BRAINMU_WEIGHTS_DIR="/content/weights", BRAINTOKEN_WEIGHTS="/content/weights",
                  BRAINMU_DEVICE="cuda:0", HF_HUB_DISABLE_XET="1")
sys.path.insert(0, "/content/brainmu-mcp/examples")
from _client import call, session
R = {}
def bank(n, d):
    R[n] = d; (OUT/"results_rosetta.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[rosetta {n}] {json.dumps(d, default=str)[:1200]}", flush=True)

async def main():
    async with session() as client:
        status = await call(client, "server_status")
        routes = status.get("routes", {})
        bank("server_status", {"device": status.get("device"),
                               "routes_present": {k: v.get("present") for k, v in routes.items()}})
        for q in ["EEG", "mouse", ""]:
            try:
                res = await call(client, "search_brainrosetta_datasets", query=q)
                ds = res.get("datasets", []) if isinstance(res, dict) else []
                bank(f"search_{q or 'all'}", {"total": res.get("total"), "catalog_total": res.get("catalog_total"),
                     "n_returned": len(ds),
                     "sample": [{k: d.get(k) for k in ("uri_name","name","access","data_ready","bytes","size_bytes","license")} for d in ds[:5]]})
                if ds:
                    # smallest ready dataset by reported bytes if present
                    def sz(d):
                        for k in ("bytes","size_bytes","reported_bytes","total_bytes"):
                            if isinstance(d.get(k),(int,float)): return d[k]
                        return 1e18
                    cand = sorted([d for d in ds if d.get("uri_name")], key=sz)[0]
                    bank("candidate", {k: cand.get(k) for k in cand.keys() if k not in ("preview","description")})
                    detail = await call(client, "search_brainrosetta_datasets", uri_name=cand["uri_name"])
                    bank("candidate_detail", detail if not isinstance(detail, dict) else
                         {k: (str(v)[:500]) for k, v in detail.items()})
                    try:
                        dl = await call(client, "download_brainrosetta_dataset", uri_name=cand["uri_name"],
                                        output_dir="/content/bt_out/rosetta_dl")
                        bank("download", dl)
                    except Exception as e:
                        bank("download_blocked", {"error": str(e)[:800]})
                    break
            except Exception as e:
                bank(f"search_{q or 'all'}_error", {"error": str(e)[:800]})
    print("ROSETTA_DONE", flush=True)
asyncio.run(main())
