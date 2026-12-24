"""Deep-test v2 scorer: exact GT, duplicate rate, placeholder glyphs, timing.
Runs against the local pipeline on the Colab VM; also reusable vs hosted API
by changing BASE in battery.parse call sites (kept local here)."""
import json, re, time
from battery import parse, vram

GT = {
    "page1_mixed.png": ["OXR Deep Test 2026", "1,248", "36 months", "7.4%", "香港大學醫學院",
                        "Vonoprazan", "92.1%", "Omeprazole", "84.3%", "Placebo", "61.0%",
                        "def parse", "result.markdown"],
    "page4_chem.png": ["Chemistry and Figures", "NaOH", "Figure 1"],
    "page5_bigtable.png": [f"Transaction item number {i+1}" for i in range(60)],
    "v2_rotated180.png": ["Rotated Document Test", "12,480", "2027-01-15"],
    "v2_merged_table.png": ["Hong Kong", "135", "Singapore", "104", "Total", "239"],
    "v2_vertical_zh.png": ["春眠不覺曉", "處處聞啼鳥", "夜來風雨聲", "花落知多少"],
    "v2_lowcontrast.png": ["Faded Photocopy", "Kowloon"],
    "v2_formulas.png": ["mc", "CO", "10", "8"],
}
ORDER = {"page2_twocol.png": ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]}

def score(fn):
    s, w, raw = parse(f"/content/docs/{fn}")
    tag = "v2_" + fn.rsplit(".", 1)[0]
    open(f"/content/battery_{tag}.json", "wb").write(raw)
    j = json.loads(raw)
    out = ((j.get("data") or {}).get("result") or {}).get("outputs") or {}
    md = out.get("markdown") or ""
    blocks = [b for p in (out.get("json") or {}).get("pages", []) for b in p.get("blocks", [])]
    # duplicate lines: normalized non-empty lines appearing more than once
    lines = [re.sub(r"\s+", "", ln) for ln in md.splitlines() if len(ln.strip()) > 8]
    dup = len(lines) - len(set(lines))
    entry = {"http": s, "wall_s": round(w, 2), "code": j.get("code"),
             "blocks": len(blocks), "types": [b["type"] for b in blocks],
             "dup_lines": dup,
             "placeholders": sum(md.count(g) for g in ["⊗", "⊠", "\\boxtimes", "\\bigtimes"]),
             "md": md[:2500]}
    if fn in GT:
        norm = lambda t: re.sub(r"\s+", "", t)
        entry["gt"] = f"{sum(norm(g) in norm(md) for g in GT[fn])}/{len(GT[fn])}"
        entry["gt_miss"] = [g for g in GT[fn] if norm(g) not in norm(md)]
    if fn in ORDER:
        pos = [md.find(x) for x in ORDER[fn]]
        entry["order_ok"] = pos == sorted(pos) and -1 not in pos
    print(fn, {k: v for k, v in entry.items() if k != "md"}, flush=True)
    return entry

if __name__ == "__main__":
    import sys
    files = sys.argv[1:] or list(GT) + list(ORDER)
    res = {fn: score(fn) for fn in files}
    res["vram"] = vram()
    open("/content/battery_v2.json", "w").write(json.dumps(res, indent=1, ensure_ascii=False))
    print("VRAM", res["vram"])
