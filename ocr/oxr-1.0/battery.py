"""Extensive deep-test battery for self-hosted OXR pipeline on Colab T4.
Assumes: layout service on :8081, vLLM on :8080, oxr serve on :8000 (started by serve_all.py),
or falls back to reporting which leg is down. Scores synthetic GT pages vs free-API baseline.
"""
import json, os, time, urllib.request, uuid, mimetypes, subprocess

def parse(path, base="http://127.0.0.1:8000/v1/parse/sync"):
    boundary = uuid.uuid4().hex; body = b""
    data = open(path, "rb").read(); fn = os.path.basename(path)
    body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{fn}\"\r\n"
             f"Content-Type: {mimetypes.guess_type(fn)[0] or 'application/octet-stream'}\r\n\r\n").encode() + data + b"\r\n"
    for name, val in [("api_key", "dummy"), ("output_formats", "markdown"), ("output_formats", "json")]:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n").encode()
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(base, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, time.time() - t0, r.read()
    except urllib.error.HTTPError as e:
        return e.code, time.time() - t0, e.read()

def vram():
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return p.stdout.strip()

if __name__ == "__main__":
    gt = json.load(open("/content/docs/ground_truth.json"))
    jobs = ["page1_mixed.png", "page2_twocol.png", "page4_chem.png", "page1_degraded.jpg",
            "page3_blank.png", "twopage.pdf", "page1_mixed.png"]
    res = {"vram_before": vram(), "jobs": {}}
    mds = {}
    for i, fn in enumerate(jobs):
        tag = fn.rsplit(".", 1)[0] + ("_rerun" if i == len(jobs) - 1 else "")
        status, wall, raw = parse(f"/content/docs/{fn}")
        open(f"/content/battery_{tag}.json", "wb").write(raw)
        try:
            j = json.loads(raw)
            meta = (j.get("data") or {}).get("metadata") or {}
            out = ((j.get("data") or {}).get("result") or {}).get("outputs") or {}
            md = out.get("markdown") or ""; mds[tag] = md
            blocks = [b for p in (out.get("json") or {}).get("pages", []) for b in p.get("blocks", [])]
            entry = {"http": status, "wall_s": round(wall, 2), "server_ms": meta.get("processing_time_ms"),
                     "code": j.get("code"), "blocks": len(blocks),
                     "types": [b["type"] for b in blocks], "md_chars": len(md)}
            if "page1" in tag:
                entry["gt_hits"] = f"{sum(s in md for s in gt['page1_mixed'])}/{len(gt['page1_mixed'])}"
                entry["gt_miss"] = [s for s in gt["page1_mixed"] if s not in md]
            if tag == "page2_twocol":
                pos = [md.find(w) for w in gt["page2_twocol_order"]]
                entry["order_ok"] = pos == sorted(pos) and -1 not in pos
            res["jobs"][tag] = entry
        except Exception as e:
            res["jobs"][tag] = {"http": status, "wall_s": round(wall, 2), "error": str(e)[:200], "raw": raw[:200].decode("utf8", "replace")}
        print(tag, res["jobs"][tag], flush=True)
    res["deterministic"] = mds.get("page1_mixed") == mds.get("page1_mixed_rerun")
    res["vram_after"] = vram()
    open("/content/battery.json", "w").write(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
