import concurrent.futures, json, sys, time
sys.path.insert(0, "/content")
from battery import parse
from battery_v2 import score

def bench(tag):
    out = {}
    e = score("page1_mixed.png"); out["page1_cold"] = e["wall_s"]
    e = score("page1_mixed.png"); out["page1_warm"] = e["wall_s"]; out["page1_gt"] = e.get("gt")
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        outs = [f.result() for f in [ex.submit(parse, "/content/docs/page2_twocol.png") for _ in range(8)]]
    out["conc8_wall"] = round(time.time() - t0, 2)
    out["conc8_codes"] = [json.loads(o[2]).get("code") for o in outs]
    e = score("page5_bigtable.png"); out["bigtable"] = e["wall_s"]; out["bigtable_gt"] = e.get("gt")
    print("BENCH", tag, json.dumps(out), flush=True)
    return out

if __name__ == "__main__":
    bench(sys.argv[1] if len(sys.argv) > 1 else "run")
