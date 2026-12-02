#!/usr/bin/env python3
"""Follow-up: does a bigger budget or temp 0 cure the runaway thinking?"""
import json, urllib.request

BASE = "http://127.0.0.1:11434/v1"
MODEL = "dr-tulu2-4b-q4"

def call(prompt, temp, mt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "temperature": temp, "max_tokens": mt}
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    print(f"temp={temp} mt={mt} PROMPT: {prompt[:50]}", flush=True)
    print(" finish:", d["choices"][0].get("finish_reason"),
          "| completion_tokens:", d.get("usage", {}).get("completion_tokens"),
          "| reasoning_chars:", len(m.get("reasoning_content") or ""), flush=True)
    print(" content:", repr((m.get("content") or "")[:300]), flush=True)
    print(flush=True)

if __name__ == "__main__":
    call("A shop sells pens at 3 for $5. How much do 24 pens cost? Give just the number in dollars.", 0.7, 8192)
    call("用中文回答：香港的首都是哪里？请用一句话回答。", 0.0, 2048)
    print("DIAG2 DONE", flush=True)
