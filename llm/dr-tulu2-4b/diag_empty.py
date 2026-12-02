#!/usr/bin/env python3
"""Diagnose empty-content responses from DR-Tulu2-4B: dump raw message
fields (content, reasoning_content, finish_reason) for the failing prompts."""
import json, urllib.request

BASE = "http://127.0.0.1:11434/v1"
MODEL = "dr-tulu2-4b-q4"

def call(prompt, temp=0.7, mt=2048):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "temperature": temp, "max_tokens": mt}
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=280) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    print("PROMPT:", prompt[:70], flush=True)
    print(" finish:", d["choices"][0].get("finish_reason"),
          "| usage:", d.get("usage"), flush=True)
    print(" content:", repr((m.get("content") or "")[:500]), flush=True)
    rc = m.get("reasoning_content") or ""
    print(" reasoning_chars:", len(rc), "| reasoning tail:",
          repr(rc[-300:]), flush=True)
    print(flush=True)

if __name__ == "__main__":
    call("用中文回答：香港的首都是哪里？请用一句话回答。")
    call("A shop sells pens at 3 for $5. How much do 24 pens cost? Give just the number in dollars.")
    call("Write a Python function fib(n) that returns the nth Fibonacci number iteratively (fib(0)=0, fib(1)=1). Return only the code.")
    call("List exactly 3 benefits of drinking water, as exactly 3 bullet points, one per line, no other text.")
    print("DIAG DONE", flush=True)
