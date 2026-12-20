"""Ask Muse Glimmer 1.5 30B IQ3 (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body),
otherwise a proven example. max_tokens defaults 1024 — reasoning
tokens count against it; 64-token budgets returned EMPTY content
in testing (pitfall 31). Writes /content/glimmer_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "model": "muse-glimmer-1.5-30b-iq3",
    "messages": [{"role": "user",
                  "content": "Write a Python function is_prime(n) and "
                             "state is_prime(97). Be concise."}],
    "max_tokens": 1024, "temperature": 0.6,
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 1024)
if cfg["max_tokens"] < 512:
    print("WARNING: max_tokens<512 risks empty content (reasoning budget)")
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/glimmer_result.json", "w"), indent=1)
print(ans["choices"][0]["message"].get("content", ""))
