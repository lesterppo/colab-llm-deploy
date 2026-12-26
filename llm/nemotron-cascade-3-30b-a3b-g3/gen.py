"""Ask Cascade-3 G3 (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body),
otherwise a proven example. Thinking is ON by default: reasoning
lands in reasoning_content and counts against max_tokens — budget
>=1024, and note temp-0 thinking loops on some simple/format/CJK
prompts (empty content, finish=length); for those send
chat_template_kwargs={"enable_thinking": false}. Keep thinking ON
for multi-step tool/agent work (pitfall 40).
Writes /content/cascade3_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "model": "cascade3",
    "messages": [{"role": "user",
                  "content": "Write a Python function is_prime(n) and "
                             "state is_prime(97). Be concise."}],
    "max_tokens": 1536, "temperature": 0,
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 1536)
if cfg["max_tokens"] < 1024:
    print("WARNING: max_tokens<1024 risks empty content (reasoning budget)")
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/cascade3_result.json", "w"), indent=1)
print(ans["choices"][0]["message"].get("content", ""))
