#!/usr/bin/env python3
"""Follow-up 2: try chat_template_kwargs.enable_thinking=false (the
llama.cpp server way of passing template variables)."""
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
    call("A shop sells pens at 3 for $5. How much do 24 pens cost? Give just the number in dollars.",
         {"chat_template_kwargs": {"enable_thinking": False}})
    call("用中文回答：香港的首都是哪里？请用一句话回答。",
         {"chat_template_kwargs": {"enable_thinking": False}})
    print("DIAG4 DONE", flush=True)
