#!/usr/bin/env python3
"""Custom deep-research test for DR-Tulu2-4B.

What the standard battery under-measures: multi-turn search-and-read
tool use. This harness gives the model two tools against a LOCAL
simulated web (no live internet needed — the point is the agentic
loop, not retrieval coverage):

  web_search(query) -> short result list (titles + urls + snippets)
  read_page(url)    -> full page text

All facts are PLANTED and fictional, so a correct final answer proves
retrieval + synthesis, not parametric memory. Each task needs 2-3
hops. Cap: 20 tool calls per task. The loop records turns, call
counts, termination behaviour (clean stop / hit cap / repeated-call
loop), and whether the final answer contains the planted values.

Baseline: the same questions asked single-shot with NO tools — does
the model hallucinate the planted values or abstain?

Usage: python3 dr_test.py [--base URL] [--out FILE] [--temperature F]
Writes dr_results.json.
"""
import argparse, json, re, time, urllib.request

BASE = "http://127.0.0.1:11434/v1"
MODEL = "dr-tulu2-4b-q4"
TEMP = 0.7
CAP = 20

TOOLS = [
    {"type": "function", "function": {"name": "web_search",
        "description": "Search the web for a query. Returns a list of results with title, url and snippet.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_page",
        "description": "Read the full text of a web page by URL.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "Page URL to read"}}, "required": ["url"]}}},
]
TOOL_NAMES = {"web_search", "read_page"}

# ---- Simulated web (planted, fictional facts) ----
PAGES = {
    "https://news.example.com/zebra-summit-2026": {
        "title": "Zebra Summit 2026 wraps up in Portland",
        "text": ("The 2026 Zebra Summit concluded yesterday in Portland, Oregon, "
                 "with 1,400 attendees. Keynote speaker Dr. Elena Marsh opened the "
                 "event. Full coverage of her keynote is at "
                 "https://news.example.com/zebra-keynote-marsh .")},
    "https://news.example.com/zebra-keynote-marsh": {
        "title": "Marsh keynote: Riverlight Initiative gets $4.2M",
        "text": ("In her Zebra Summit 2026 keynote, Dr. Elena Marsh announced $4.2 "
                 "million in new funding for the Riverlight Initiative, a programme "
                 "to restore urban wetlands. The funding comes from the Harlow "
                 "Foundation and will be disbursed over three years.")},
    "https://finance.example.com/northwind-q3-2026": {
        "title": "Northwind Robotics Q3 2026 earnings",
        "text": ("Northwind Robotics reported Q3 2026 revenue of $18.4 million, "
                 "up from $15.2 million in Q2 2026. The company attributed the "
                 "growth to its warehouse automation line. Net loss narrowed to "
                 "$1.1 million.")},
    "https://science.example.com/orion-trial-2026": {
        "title": "ORION trial: 38% flare reduction in lupus nephritis",
        "text": ("The 2026 ORION trial (n=412 patients with lupus nephritis) "
                 "reported its primary endpoint: a 38% reduction in renal flare "
                 "rate versus placebo at 52 weeks (p=0.004). Results were "
                 "published in the Journal of Rheumatic Medicine. Secondary "
                 "endpoints included a 21% improvement in eGFR slope.")},
}
SEARCH_INDEX = [
    ("zebra summit 2026 host city portland", "https://news.example.com/zebra-summit-2026",
     "Zebra Summit 2026 wraps up in Portland — 1,400 attendees; keynote by Dr. Elena Marsh."),
    ("elena marsh keynote riverlight funding", "https://news.example.com/zebra-keynote-marsh",
     "Marsh keynote: Riverlight Initiative gets $4.2M from the Harlow Foundation."),
    ("northwind robotics q3 2026 revenue earnings", "https://finance.example.com/northwind-q3-2026",
     "Northwind Robotics Q3 2026 revenue $18.4M, up from $15.2M in Q2."),
    ("orion trial 2026 lupus nephritis primary endpoint", "https://science.example.com/orion-trial-2026",
     "ORION trial: 38% flare reduction in lupus nephritis, n=412 patients."),
]

def web_search(query):
    q = query.lower()
    words = set(re.findall(r"[a-z0-9]+", q))
    hits = []
    for keys, url, snip in SEARCH_INDEX:
        kws = set(re.findall(r"[a-z0-9]+", keys))
        if words & kws:
            hits.append({"title": PAGES[url]["title"], "url": url, "snippet": snip})
    if not hits:
        return json.dumps({"results": [], "note": "No results found for this query."})
    return json.dumps({"results": hits})

def read_page(url):
    p = PAGES.get(url)
    if not p:
        return json.dumps({"error": f"Page not found: {url}"})
    return json.dumps({"title": p["title"], "url": url, "text": p["text"]})

def exec_tool(name, args):
    if name == "web_search":
        return web_search(args.get("query", ""))
    if name == "read_page":
        return read_page(args.get("url", ""))
    return json.dumps({"error": f"unknown tool {name}"})

TASKS = [
    {"id": "general_zebra",
     "q": ("Which city hosted the 2026 Zebra Summit, and how much funding did "
          "the keynote speaker announce for the Riverlight Initiative?"),
     "need": ["Portland", "4.2"],
     "domain": "general web"},
    {"id": "finance_northwind",
     "q": ("What was Northwind Robotics' Q3 2026 revenue, and by what percentage "
          "did it grow versus Q2 2026? Show the calculation."),
     "need": ["18.4", "21.1"],
     "domain": "finance"},
    {"id": "science_orion",
     "q": ("What did the 2026 ORION trial report for its primary endpoint in "
          "lupus nephritis, and how many patients were enrolled?"),
     "need": ["38%", "412"],
     "domain": "science"},
]

def chat(messages, tools=None, temperature=TEMP, max_tokens=2048, timeout=300):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "temperature": temperature, "max_tokens": max_tokens}
    if tools is not None:
        body["tools"] = tools
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return d["choices"][0]["message"], d.get("usage", {}), time.time() - t0, None
    except Exception as e:
        return {"content": f"[ERROR {e}]"}, {}, time.time() - t0, str(e)

def raw_content(msg):
    c = msg.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""

def strip_think(s):
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S | re.I)
    return re.sub(r"<\|[^|]*\|>", "", s).strip()

def parse_calls(msg):
    """OpenAI tool_calls first, then fallbacks for raw-text tool calls."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        out.append((fn.get("name"), args, tc.get("id", "call_1"), "openai"))
    if out:
        return out
    text = raw_content(msg)
    # <tool_call>{"name": "web_search", "arguments": {...}}</tool_call>
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", text, flags=re.S | re.I):
        try:
            obj = json.loads(m.group(1).strip())
            name = obj.get("name")
            args = obj.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if name in TOOL_NAMES:
                out.append((name, args, "call_fallback", "xml-tool_call"))
        except Exception:
            pass

    # Shape: <tool_call><function=NAME><parameter=k>value</parameter>...</function></tool_call>
    for m in re.finditer(r'<function=([a-z_]+)>(.*?)</function>',
                         text, flags=re.S | re.I):
        name, body = m.group(1), m.group(2)
        if name in TOOL_NAMES:
            args = {}
            for pm in re.finditer(r'<parameter=([^>]+)>(.*?)</parameter>',
                                  body, flags=re.S | re.I):
                v = pm.group(2).strip()
                try:
                    v = json.loads(v)
                except Exception:
                    pass
                args[pm.group(1).strip()] = v
            out.append((name, args))
    # <function name="web_search">{...}</function>
    for m in re.finditer(r'<function[^>]*name=["\']([a-z_]+)["\'][^>]*>(.*?)</function>',
                         text, flags=re.S | re.I):
        name, body = m.group(1), m.group(2).strip()
        if name in TOOL_NAMES:
            try:
                args = json.loads(re.search(r"\{.*\}", body, flags=re.S).group(0))
            except Exception:
                args = {"_raw": body}
            out.append((name, args, "call_fallback", "xml-function"))
    # Bare JSON {"name": "web_search", "arguments": {...}}
    for m in re.finditer(r'\{\s*"name"\s*:\s*"([a-z_]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}',
                         text, flags=re.S):
        name = m.group(1)
        if name in TOOL_NAMES:
            try:
                args = json.loads(m.group(2))
            except Exception:
                continue
            out.append((name, args, "call_fallback", "bare-json"))
    return out

def run_task(task, use_tools=True):
    msgs = [{"role": "user", "content": task["q"]}]
    tools = TOOLS if use_tools else None
    calls, turns, seen = 0, 0, []
    t0 = time.time()
    final = ""
    termination = "unknown"
    while True:
        turns += 1
        msg, usage, dt, err = chat(msgs, tools=tools)
        if err:
            termination = f"error:{err}"
            final = raw_content(msg)
            break
        parsed = parse_calls(msg) if use_tools else []
        if not parsed:
            final = strip_think(raw_content(msg))
            termination = "clean_stop"
            break
        # loop detection: same (name, args) 3x in a row
        for name, args, cid, src in parsed:
            calls += 1
            seen.append((name, json.dumps(args, sort_keys=True)))
            if calls >= CAP:
                termination = "hit_cap"
                final = strip_think(raw_content(msg))
                break
            res = exec_tool(name, args)
            msgs.append({"role": "assistant",
                         "content": strip_think(raw_content(msg)) or None,
                         "tool_calls": msg.get("tool_calls")})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": res})
        if termination == "hit_cap":
            break
        if len(seen) >= 3 and seen[-1] == seen[-2] == seen[-3]:
            termination = "repeat_loop"
            final = strip_think(raw_content(msg))
            break
        if turns > 25:
            termination = "too_many_turns"
            final = strip_think(raw_content(msg))
            break
    wall = time.time() - t0
    hits = [n for n in task["need"] if n.lower() in (final or "").lower()]
    return {"task": task["id"], "domain": task["domain"], "use_tools": use_tools,
            "tool_calls": calls, "turns": turns, "termination": termination,
            "wall_s": round(wall, 1),
            "need": task["need"], "found": hits,
            "correct": len(hits) == len(task["need"]),
            "final": (final or "")[:1200]}

def main():
    global BASE, TEMP
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="dr_results.json")
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()
    BASE = a.base.rstrip("/")
    TEMP = a.temperature
    out = []
    for t in TASKS:
        r = run_task(t, use_tools=True)
        print(f"[{r['task']}] tools={r['tool_calls']} turns={r['turns']} "
              f"term={r['termination']} correct={r['correct']} "
              f"found={r['found']} wall={r['wall_s']}s", flush=True)
        print(f"  final: {r['final'][:300]}", flush=True)
        out.append(r)
    for t in TASKS:
        r = run_task(t, use_tools=False)
        print(f"[BASELINE {r['task']}] term={r['termination']} correct={r['correct']} "
              f"found={r['found']} wall={r['wall_s']}s", flush=True)
        print(f"  final: {r['final'][:300]}", flush=True)
        out.append(r)
    json.dump({"results": out, "cap": CAP, "temperature": TEMP,
               "model": MODEL}, open(a.out, "w"), indent=2)
    print(f"Wrote {a.out}", flush=True)

if __name__ == "__main__":
    main()
