#!/usr/bin/env python3
"""Brainmu-MCP agentic task on Colab: agent client over stdio MCP.
Task: check server, encode motor EEG, select C3 tokens 0-500ms post-cue,
align key-press events, verify ids match direct BrainToken phase.
"""
import asyncio, json, os, sys, time
from pathlib import Path
import numpy as np

OUT = Path("/content/bt_out"); OUT.mkdir(parents=True, exist_ok=True)
os.environ["BRAINMU_WEIGHTS_DIR"] = "/content/weights"
os.environ["BRAINTOKEN_WEIGHTS"] = "/content/weights"
os.environ["BRAINMU_DEVICE"] = "cuda:0"
os.environ["HF_HUB_DISABLE_XET"] = "1"
sys.path.insert(0, "/content/brainmu-mcp/examples")
from _client import call, session

R = {}
def bank(name, data):
    R[name] = data
    (OUT/"results_mcp.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[mcp {name}] {json.dumps(data, default=str)[:900]}", flush=True)

async def main():
    t0 = time.time()
    async with session() as client:
        tools = await client.list_tools()
        bank("tools", {"n_tools": len(tools.tools), "names": [t.name for t in tools.tools]})
        status = await call(client, "server_status")
        bank("server_status", status)
        # event alignment (vendor verify case, exact expected [1,2,0])
        work = Path("/content/bt_out/mcp_work"); work.mkdir(exist_ok=True)
        trials, keys, matched = work/"trials.npz", work/"keys.npz", work/"matched.npz"
        np.savez(trials, trial_id=["t1","t2","t3"], stimulus_id=["A","B","A"], onset_s=[0.,1.,3.])
        np.savez(keys, timestamps_s=[10.2,11.,11.,12.], event_id=[1,2,3,4], values=["L","L","R","R"])
        rep = await call(client, "align_to_neural_windows", trials_npz_path=str(trials), trial_window_s=[0,1],
                         samples_npz_path=str(keys), sync_points_s=[[10,0]], output_npz_path=str(matched))
        with np.load(matched) as z:
            bank("align", {"counts": z["sample_counts"].tolist(), "unmatched": rep.get("unmatched_events")})
        # encode motor EEG
        with np.load("/content/braintoken/examples/data/human_eeg.npz") as z:
            signal, channels, fs, cue = z["eeg"], z["channels"], float(z["fs"]), float(z["cue_s"])
        prepared, bundle = work/"eeg.npz", work/"bundle"
        np.savez(prepared, data=signal, fs=fs, unit="V", channel_names=channels)
        te = time.time()
        enc = await call(client, "encode_neural", entry="human/eeg", npz_path=str(prepared),
                         output_dir=str(bundle),
                         representations=["encoder_features","prequant","decoder_features"])
        bank("encode_neural", {"elapsed_s": round(time.time()-te,1), "report": enc})
        info = await call(client, "inspect_neural_bundle", bundle_dir=str(bundle))
        bank("inspect", info)
        with np.load(bundle/"tokens_and_side.npz") as z:
            ids = z["ids_flat"]
        direct = np.load(OUT/"human_eeg_ids.npy") if (OUT/"human_eeg_ids.npy").exists() else None
        bank("ids_check", {"shape": list(ids.shape), "first_token": ids[0].tolist(),
                           "matches_direct_braintoken": bool(direct is not None and np.array_equal(ids, direct)),
                           "expected_first": [2326,2546,74,2262,3316,1177,641,3610]})
        # agentic selection: C3, first 500ms after motor cue, all 5 representations
        cuef = work/"cue.npz"
        np.savez(cuef, trial_id=["S001R03-1"], stimulus_id=["right_fist"], onset_s=[cue])
        sel = work/"c3_selected.npz"
        if sel.exists(): sel.unlink()
        widths = {"ids":8,"encoder_features":1024,"prequant":64,"codevec":64,"decoder_features":1024}
        srep = await call(client, "select_neural_tokens", bundle_dir=str(bundle), trials_npz_path=str(cuef),
                          trial_window_s=[0,.5], time_mode="contained", channels=["C3"],
                          representation=list(widths), output_npz_path=str(sel.resolve()))
        with np.load(sel) as z:
            bank("select_c3", {"report": srep, "token_indices": z["token_indices"].tolist(),
                               "coordinates": z["coordinates"].tolist(),
                               "shapes": {k: list(z[k].shape) for k in widths if k in z},
                               "ids_match_bundle_rows": bool(np.array_equal(z["ids"], ids[z["token_indices"]]))})
    bank("done", {"elapsed_s": round(time.time()-t0)})
    print("MCP_DONE", flush=True)

asyncio.run(main())
