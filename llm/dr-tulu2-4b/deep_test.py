#!/usr/bin/env python3
"""Deep test for DR-Tulu2-4B (Q4_K_M GGUF) on Colab T4 via llama.cpp (b12669).

Runs VM-side against http://127.0.0.1:11434/v1 (localhost avoids the
tunnel/proxy body-swallow quirk). Axes mirror the Inkling/Saluki deep
tests: throughput, tool calling (6), reasoning (12), instruction
following (3), needle-in-haystack @~11k/~14k, multilingual ZH, temp-0
consistency, VRAM, plus a short coding spot check.
Sampling: temp 0 for determinism (vendor default is temp 1.0, noted in
report); generous max_tokens budgets — K2 is a reasoning model and the
trace counts against max_tokens.

K2-specific notes (from the GGUF chat template, IFM/K2-Horizon-7B-GGUF):
- tool_call_format default 'xml' (json / xml / xml_typed supported),
  tool_presentation_format default 'markdown'. llama-server renders the
  template with --jinja; whether it parses the model's XML tool calls
  back into OpenAI tool_calls is UNKNOWN until probed. This harness
  therefore scores tool_calls first, then falls back to parsing XML-ish
  tool calls out of the raw content, and records which path fired.
- Reasoning may arrive as reasoning_content or as <think> blocks inside
  content; content() strips <think>...</think> before scoring.

Usage: python3 deep_test.py [--base http://127.0.0.1:11434/v1] [--out FILE]
Writes results JSON to --out (default k2_deep_results.json).
Aborts the battery if VRAM used < 1GB after load (silent CPU fallback).
"""
import argparse, json, re, subprocess, sys, time, urllib.request

BASE = "http://127.0.0.1:11434/v1"
MODEL = "dr-tulu2-4b-q4"
TEMP = 0.7

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Current time in a timezone",
        "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}},
    {"type": "function", "function": {"name": "get_stock_price", "description": "Stock price for a ticker",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "book_flight", "description": "Book a flight",
        "parameters": {"type": "object", "properties": {
            "passenger": {"type": "object", "properties": {"name": {"type": "string"}, "passport": {"type": "string"}}, "required": ["name", "passport"]},
            "origin": {"type": "string"}, "destination": {"type": "string"},
            "cabin": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]}},
            "required": ["passenger", "origin", "destination", "cabin"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}

results = []
def check(axis, name, passed, detail):
    results.append({"axis": axis, "name": name, "pass": bool(passed),
                    "detail": str(detail)[:600]})
    print(f"{'PASS' if passed else 'FAIL'} [{axis}] {name}: {str(detail)[:200]}", flush=True)

def chat(messages, tools=None, tool_choice=None, temperature=None,
         max_tokens=1024, timeout=300):
    if temperature is None:
        temperature = TEMP
    body = {"model": MODEL, "messages": messages, "stream": False,
            "temperature": temperature, "max_tokens": max_tokens}
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        dt = time.time() - t0
        msg = d["choices"][0]["message"]
        msg["_reasoning_chars"] = len(msg.get("reasoning_content") or "")
        msg["_finish"] = d["choices"][0].get("finish_reason")
        return msg, d.get("usage", {}), dt, d
    except Exception as e:
        return {"content": f"[ERROR {e}]", "tool_calls": None}, {}, time.time() - t0, {}

def raw_content(msg):
    c = msg.get("content")
    if isinstance(c, list):
        return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""

def content(msg):
    # Strip <think>...</think> reasoning blocks before scoring.
    c = raw_content(msg)
    c = re.sub(r"<think>.*?</think>", "", c, flags=re.S | re.I)
    c = re.sub(r"<\|[^|]*\|>", "", c)
    return c.strip()

def parse_xml_tool_calls(text):
    """Fallback: extract K2-style XML tool calls from raw content.

    Tries several shapes: <tool_call><function name="X">{json}</function>,
    <invoke name="X">...</invoke>, <function=X>...</function>, and bare
    <function name="X"> JSON. Returns [(name, args_dict)].
    """
    out = []
    if not text:
        return out
    # Shape 1: <function name="get_weather">{...json...}</function>
    for m in re.finditer(r'<function[^>]*name=["\']([a-z_]+)["\'][^>]*>(.*?)</function>',
                         text, flags=re.S | re.I):
        name, body = m.group(1), m.group(2).strip()
        if name in TOOL_NAMES:
            out.append((name, _parse_args(body)))
    # Shape 2: <invoke name="X"><parameter name="k">v</parameter>...</invoke>
    for m in re.finditer(r'<invoke[^>]*name=["\']([a-z_]+)["\'][^>]*>(.*?)</invoke>',
                         text, flags=re.S | re.I):
        name, body = m.group(1), m.group(2)
        if name in TOOL_NAMES:
            args = {}
            for pm in re.finditer(r'<parameter[^>]*name=["\']([^"\']+)["\'][^>]*>(.*?)</parameter>',
                                  body, flags=re.S | re.I):
                args[pm.group(1)] = pm.group(2).strip()
            out.append((name, args))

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
    # Shape 3: <tool_call> ... {"name": "X", "arguments": {...}} ... </tool_call>
    for m in re.finditer(r'<tool_call>(.*?)</tool_call>', text, flags=re.S | re.I):
        try:
            obj = json.loads(m.group(1).strip())
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            args = obj.get("arguments") or (obj.get("function") or {}).get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if name in TOOL_NAMES:
                out.append((name, args))
        except Exception:
            pass
    return out

def _parse_args(s):
    s = s.strip()
    # Strip XML-ish wrappers around a JSON object
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {"_raw": s}
    return {"_raw": s}

def tcalls(msg):
    """Returns (calls, source) where source is 'openai' or 'xml-fallback'."""
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {"_raw": args}
        out.append((fn.get("name"), args))
    if out:
        return out, "openai"
    xml = parse_xml_tool_calls(raw_content(msg))
    if xml:
        return xml, "xml-fallback"
    return [], "none"

def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.split()[0])
    except Exception:
        return -1

def stream_probe(prompt, max_tokens=200):
    """TTFT + decode tok/s via SSE stream."""
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "temperature": TEMP, "max_tokens": max_tokens}
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; n_tok = 0; last = None
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except Exception as e:
        return -1, 0, time.time() - t0, 0
    with resp as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except Exception:
                continue
            ch = d.get("choices", [{}])[0]
            delta = ch.get("delta", {})
            piece = delta.get("content") or delta.get("reasoning_content")
            if piece:
                if first is None:
                    first = time.time() - t0
                n_tok += 1
                last = time.time()
            if ch.get("finish_reason"):
                last = time.time()
    total = (last or time.time()) - t0
    dec = n_tok / max(total - (first or 0), 0.01) if n_tok else 0
    return (first if first is not None else -1), n_tok, total, dec

def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="dr_tulu2_deep_results.json")
    ap.add_argument("--temperature", type=float, default=0.7)
    global TEMP
    a = ap.parse_args()
    BASE = a.base.rstrip("/")
    TEMP = a.temperature
    print(f"temperature={TEMP}", flush=True)

    vram = vram_mib()
    print(f"VRAM after load: {vram} MiB", flush=True)
    if vram < 1024:
        print("ABORT: VRAM < 1GB — server is on CPU (silent fallback).", flush=True)
        json.dump({"fatal": "cpu_fallback", "vram_mib": vram}, open(a.out, "w"))
        sys.exit(2)

    tool_format_probe = {}

    # ---- A. Throughput ----
    msg, usage, dt, _ = chat([{"role": "user", "content": "What is 2+2? Answer with just the number."}], max_tokens=512)
    check("A", "smoke_2plus2", "4" in content(msg),
          f"finish={msg.get('_finish')} reasoning_chars={msg.get('_reasoning_chars')} | {content(msg)!r}")
    ttft, ntok, total, dec = stream_probe(
        "Write a 150-word paragraph about why the sky is blue.", max_tokens=200)
    check("A", "throughput_stream", dec > 0,
          f"TTFT={ttft:.2f}s tokens={ntok} total={total:.1f}s decode={dec:.1f} tok/s")
    filler = ("The quick brown fox jumps over the lazy dog. " * 900)
    msg, usage, dt, _ = chat([{"role": "user", "content": filler + "\n\nReply with only the word DONE."}], max_tokens=512)
    pt = usage.get("prompt_tokens", 0)
    check("A", "prefill_long", "done" in norm(content(msg)),
          f"prompt_tokens={pt} wall={dt:.1f}s prefill~{pt/max(dt,0.01):.0f} tok/s reply={content(msg)!r} finish={msg.get('_finish')}")

    # ---- B. Tool calling (6) ----
    m, _, _, _ = chat([{"role": "user", "content": "What is the weather in Hong Kong in celsius?"}],
                      tools=TOOLS, max_tokens=1024)
    t, src = tcalls(m)
    tool_format_probe = {"raw_content": raw_content(m)[:2000],
                         "raw_tool_calls": m.get("tool_calls"),
                         "parsed": str(t), "source": src,
                         "reasoning_chars": m.get("_reasoning_chars")}
    check("B", "single_tool", len(t) == 1 and t[0][0] == "get_weather" and t[0][1].get("city", "").lower().startswith("hong kong"),
          f"via={src} {t} | raw={raw_content(m)[:300]!r}")
    m, _, _, _ = chat([{"role": "user", "content": "Get the weather in Hong Kong (celsius), the time in Asia/Tokyo, and the stock price of AAPL."}],
                      tools=TOOLS, max_tokens=1024)
    t, src = tcalls(m)
    names = {x[0] for x in t}
    check("B", "parallel_3", names == {"get_weather", "get_time", "get_stock_price"}, f"via={src} {t}")
    # multi-turn loop: HK weather -> feed result -> Tokyo time
    m1, _, _, _ = chat([{"role": "user", "content": "What is the weather in Hong Kong?"}],
                       tools=TOOLS, max_tokens=1024)
    t1, src1 = tcalls(m1)
    ok_loop = False; detail = f"via={src1} {t1}"
    if t1:
        msgs = [{"role": "user", "content": "What is the weather in Hong Kong?"},
                {"role": "assistant", "content": content(m1), "tool_calls": m1.get("tool_calls")},
                {"role": "tool", "tool_call_id": (m1.get("tool_calls") or [{}])[0].get("id", "call_1"),
                 "content": json.dumps({"city": "Hong Kong", "temp_c": 24, "condition": "sunny"})},
                {"role": "user", "content": "Thanks. Now what time is it in Tokyo?"}]
        m2, _, _, _ = chat(msgs, tools=TOOLS, max_tokens=1024)
        t2, src2 = tcalls(m2)
        ok_loop = any(n == "get_time" for n, _ in t2)
        detail = f"turn1 via={src1} {t1} turn2 via={src2} {t2} | {content(m2)[:120]}"
    check("B", "multiturn_loop", ok_loop, detail)
    m, _, _, _ = chat([{"role": "user", "content": "Book an economy flight for Alice Wong, passport K1234567, from Hong Kong to Tokyo."}],
                      tools=TOOLS, max_tokens=1024)
    t, src = tcalls(m)
    ok_nested = False
    if t and t[0][0] == "book_flight":
        ar = t[0][1]
        p = ar.get("passenger", {})
        ok_nested = (p.get("name") == "Alice Wong" and p.get("passport") == "K1234567"
                     and ar.get("cabin") == "economy" and ar.get("origin", "").lower().find("hong") >= 0)
    check("B", "nested_enum", ok_nested, f"via={src} {t}")
    m, _, _, _ = chat([{"role": "user", "content": "Tell me a one-sentence joke about cats."}],
                      tools=TOOLS, max_tokens=1024)
    t, src = tcalls(m)
    check("B", "no_tool_needed", len(t) == 0 and not content(m).startswith("[ERROR"), f"via={src} {content(m)[:150]}")
    m, _, _, _ = chat([{"role": "user", "content": "Tell me a joke."}],
                      tools=TOOLS,
                      tool_choice={"type": "function", "function": {"name": "get_weather"}},
                      max_tokens=1024)
    t, src = tcalls(m)
    check("B", "forced_tool_choice", len(t) >= 1 and t[0][0] == "get_weather",
          f"via={src} {t} | {content(m)[:120]}")

    # ---- C. Reasoning (12) ----
    problems = [
        ("arith1", "A train travels 60 km in 45 minutes. At the same speed, how far does it travel in 2 hours? Give just the number of km.", "160"),
        ("arith2", "What is 17 x 19? Give just the number.", "323"),
        ("arith3", "A shop sells pens at 3 for $5. How much do 24 pens cost? Give just the number in dollars.", "40"),
        ("arith4", "What is 9 x 8? Give just the number.", "72"),
        ("logic_knights", "On an island, knights always tell the truth and knaves always lie. A says: 'B is a knave.' B says: 'A and I are the same type.' Who is the knave? Answer with just A or B.", "B"),
        ("logic_portrait", "A man looks at a portrait and says: 'Brothers and sisters I have none, but this man's father is my father's son.' Who is in the portrait? Answer: his son / himself / his father.", "son"),
        ("logic_monty", "In the Monty Hall problem with 3 doors, you pick door 1, the host opens door 3 revealing a goat. Should you switch to door 2 or stay? Answer with just 'switch' or 'stay'.", "switch"),
        ("looksay", "In the look-and-say sequence 1, 11, 21, 1211, 111221, what is the next term? Give just the number.", "312211"),
        ("combinatorics", "How many 3-digit numbers have digits that sum to 10? Give just the number.", "54"),
        ("wordprob", "Maria has twice as many apples as Tom. Together they have 36 apples. How many does Maria have? Give just the number.", "24"),
        ("seq", "What is the next number in the sequence 2, 6, 12, 20, 30? Give just the number.", "42"),
        ("age", "A father is 3 times as old as his son. In 12 years he will be twice as old. How old is the son now? Give just the number.", "12"),
    ]
    for name, q, expect in problems:
        m, _, _, _ = chat([{"role": "user", "content": q}], max_tokens=2048, timeout=900)
        txt = norm(content(m))
        if expect.isdigit():
            nums = re.findall(r"\d+", txt)
            passed = bool(nums) and nums[-1] == expect
            detail = f"expect={expect} got_last_num={nums[-1] if nums else None} | {content(m)[:200]}"
        else:
            passed = expect.lower() in txt
            detail = f"expect={expect} | {content(m)[:200]}"
        check("C", name, passed, detail)

    # ---- D. Instruction following (3) ----
    m, _, _, _ = chat([{"role": "user", "content": 'Return ONLY this JSON object, no other text: {"name": "Ada", "age": 36, "city": "London"}.'}], max_tokens=1024)
    raw = (content(m) or "").strip()
    try:
        obj = json.loads(raw)
        ok = obj == {"name": "Ada", "age": 36, "city": "London"}
    except Exception:
        ok = False
    check("D", "strict_json", ok, raw[:200])
    msgs = [{"role": "system", "content": "You are a pirate. Speak like a pirate in every reply."},
            {"role": "user", "content": "What is the capital of France?"}]
    m, _, _, _ = chat(msgs, max_tokens=512)
    t1 = "paris" in norm(content(m)) and any(w in norm(content(m)) for w in ["arr", "matey", "ye", "ahoy", "aye"])
    msgs.append({"role": "assistant", "content": content(m)})
    msgs.append({"role": "user", "content": "And what is 2+3?"})
    m, _, _, _ = chat(msgs, max_tokens=512)
    t2 = "5" in content(m) and any(w in norm(content(m)) for w in ["arr", "matey", "ye", "ahoy", "aye"])
    msgs.append({"role": "assistant", "content": content(m)})
    msgs.append({"role": "user", "content": "Say goodbye."})
    m, _, _, _ = chat(msgs, max_tokens=512)
    t3 = any(w in norm(content(m)) for w in ["arr", "matey", "ye", "ahoy", "aye", "farewell"])
    check("D", "persona_3turn", t1 and t2 and t3, f"turns pirate: {t1},{t2},{t3}")
    m, _, _, _ = chat([{"role": "user", "content": "List exactly 3 benefits of drinking water, as exactly 3 bullet points, one per line, no other text."}], max_tokens=1024)
    lines = [l for l in (content(m) or "").strip().splitlines() if l.strip()]
    bullets = [l for l in lines if l.strip().startswith(("-", "*", "•")) or re.match(r"\d+[.)]", l.strip())]
    check("D", "exact_3_bullets", len(bullets) == 3 and len(lines) == 3, f"lines={len(lines)} bullets={len(bullets)} | {content(m)[:200]}")

    # ---- E. Needle-in-haystack ----
    filler_sent = "The history of the Roman Empire spans many centuries of trade, war, and law. "
    def needle_test(target_tokens, needle, q):
        n_chars = target_tokens * 4
        reps = n_chars // len(filler_sent) + 1
        hay = (filler_sent * reps)[:n_chars]
        mid = len(hay) // 2
        doc = hay[:mid] + f" {needle} " + hay[mid:]
        m, usage, dt, _ = chat([{"role": "user", "content": f"Read the following text and answer the question.\n\n{doc}\n\nQuestion: {q}\nAnswer with just the requested value."}],
                               max_tokens=1024, timeout=900)
        return content(m), usage.get("prompt_tokens", 0)
    ans, ptok = needle_test(10000, "The secret code is BLUE-FALCON-7.", "What is the secret code?")
    check("E", "needle_10k", "BLUE-FALCON-7" in (ans or ""), f"prompt_tokens={ptok} | {ans[:150]}")
    ans, ptok = needle_test(13000, "The secret code is RED-TIGER-42.", "What is the secret code?")
    check("E", "needle_13k", "RED-TIGER-42" in (ans or ""), f"prompt_tokens={ptok} | {ans[:150]}")

    # ---- F. Multilingual ZH ----
    m, _, _, _ = chat([{"role": "user", "content": "用中文回答：香港的首都是哪里？请用一句话回答。"}], max_tokens=1024)
    check("F", "zh_qa", "香港" in (content(m) or ""), content(m)[:200])
    m, _, _, _ = chat([{"role": "user", "content": "Translate to English: 人工智能正在改变医疗行业。"}], max_tokens=1024)
    check("F", "zh_to_en", "artificial intelligence" in norm(content(m)) and any(w in norm(content(m)) for w in ["medical", "healthcare", "medicine"]), content(m)[:200])
    m, _, _, _ = chat([{"role": "user", "content": "Translate to Chinese: The weather in Tokyo is sunny today."}], max_tokens=1024)
    check("F", "en_to_zh", "东京" in (content(m) or "") and "晴" in (content(m) or ""), content(m)[:200])

    # ---- G. Consistency (temp 0) ----
    q = "What is the capital of Australia? Answer with just the city name."
    m1, _, _, _ = chat([{"role": "user", "content": q}], max_tokens=512)
    m2, _, _, _ = chat([{"role": "user", "content": q}], max_tokens=512)
    check("G", "temp0_consistency", norm(content(m1)) == norm(content(m2)) and "canberra" in norm(content(m1)),
          f"run1={content(m1)!r} run2={content(m2)!r}")

    # ---- V. Coding spot check ----
    m, _, _, _ = chat([{"role": "user", "content": "Write a Python function fib(n) that returns the nth Fibonacci number iteratively (fib(0)=0, fib(1)=1). Return only the code."}], max_tokens=1024)
    code = content(m) or ""
    ok_code = "def fib" in code and "for" in code or "while" in code
    check("V", "code_fib", ok_code, code[:300])

    # ---- H. VRAM peak ----
    vram_end = vram_mib()
    check("H", "vram_end", vram_end > 1024, f"VRAM after load={vram} MiB, end={vram_end} MiB")

    summary = {}
    for r in results:
        summary.setdefault(r["axis"], [0, 0])
        summary[r["axis"]][1] += 1
        if r["pass"]:
            summary[r["axis"]][0] += 1
    print("\nSUMMARY:", json.dumps(summary), flush=True)
    json.dump({"results": results, "summary": summary,
               "tool_format_probe": tool_format_probe,
               "vram_after_load_mib": vram, "vram_end_mib": vram_end},
              open(a.out, "w"), indent=2)
    print(f"Wrote {a.out}", flush=True)

if __name__ == "__main__":
    main()
