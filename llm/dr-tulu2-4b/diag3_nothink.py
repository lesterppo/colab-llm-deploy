#!/usr/bin/env python3
"""Follow-up: does enable_thinking=false (template knob) cure the
runaway thinking on the failing prompts? llama-server passes
enable_thinking to the Jinja template."""
import json, urllib.request

BASE = "http://127.0.0.1:11434/v1"
MODEL = "dr-tulu2-4b-q4"

def call(prompt, extra=None, temp=0.7, mt=1024):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "stream": False, "temperature": temp, "max_tokens": mt}
    if extra:
        body.update(extra)
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=280) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    print(f"extra={extra} PROMPT: {prompt[:50]}", flush=True)
    print(" finish:", d["choices"][0].get("finish_reason"),
          "| completion_tokens:", d.get("usage", {}).get("completion_tokens"),
          "| reasoning_chars:", len(m.get("reasoning_content") or ""), flush=True)
    print(" content:", repr((m.get("content") or "")[:300]), flush=True)
    print(flush=True)

if __name__ == "__main__":
    call("用中文回答：香港的首都是哪里？请用一句话回答。", {"enable_thinking": False})
    call("A shop sells pens at 3 for $5. How much do 24 pens cost? Give just the number in dollars.", {"enable_thinking": False})
    call("Write a Python function fib(n) that returns the nth Fibonacci number iteratively (fib(0)=0, fib(1)=1). Return only the code.", {"enable_thinking": False})
    print("DIAG3 DONE", flush=True)
