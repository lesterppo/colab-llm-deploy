import json, time, concurrent.futures
from battery import parse, vram
res = {}
# big table + tiny + malformed
for fn in ["page5_bigtable.png", "page6_tiny.png"]:
    s, w, raw = parse(f"/content/docs/{fn}")
    open(f"/content/battery_{fn.rsplit('.',1)[0]}.json", "wb").write(raw)
    j = json.loads(raw); out = ((j.get("data") or {}).get("result") or {}).get("outputs") or {}
    md = out.get("markdown") or ""
    entry = {"http": s, "wall_s": round(w, 2), "code": j.get("code"), "md_chars": len(md)}
    if "bigtable" in fn:
        entry["rows_found"] = sum(f"Transaction item number {i+1}" in md for i in range(60))
        entry["amounts_found"] = sum(f"{(i+1)*13}.50" in md for i in range(60))
    else:
        entry["clauses_found"] = [sz for sz in [30, 24, 19, 15] if f"Clause at {sz}px" in md]
    res[fn] = entry; print(fn, entry, flush=True)
# concurrency: 4 parallel two-column pages
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(4) as ex:
    futs = [ex.submit(parse, "/content/docs/page2_twocol.png") for _ in range(4)]
    outs = [f.result() for f in futs]
res["concurrency4"] = {"wall_s": round(time.time() - t0, 2),
                       "codes": [json.loads(r[2]).get("code") for r in outs],
                       "each_s": [round(r[1], 2) for r in outs]}
print("concurrency4", res["concurrency4"], flush=True)
res["vram"] = vram()
open("/content/battery2.json", "w").write(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
