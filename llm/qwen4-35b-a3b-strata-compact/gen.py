#!/usr/bin/env python3
"""Example chat against the Strata endpoint. Prompt from argv or /content/gen_config.json
{"prompt": "...", "max_tokens": 512, "temperature": 0, "thinking": false}.
Thinking: launch default off; per-request on via chat_template_kwargs
{"enable_thinking": true} (proven: reasoning_tokens>0). Anthropic /v1/messages also works."""
import json, sys, urllib.request, os
cfg = {}
if os.path.exists("/content/gen_config.json"):
    cfg = json.load(open("/content/gen_config.json"))
prompt = sys.argv[1] if len(sys.argv) > 1 else cfg.get("prompt", "Reply with exactly: STRATA_OK")
body = {"model": "qwen4-35b-a3b-compact",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": cfg.get("temperature", 0),
        "max_tokens": cfg.get("max_tokens", 512)}
if cfg.get("thinking"):
    body["chat_template_kwargs"] = {"enable_thinking": True}
rq = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=600) as r:
    d = json.loads(r.read())
print(d["choices"][0]["message"].get("content") or "")
print("usage:", d.get("usage"), file=sys.stderr)
