"""Ask Neutrino-2 (VM-side client, OpenAI-compatible on :18080).

Reads /content/gen_config.json if present (a chat-completions body),
otherwise a proven example. Reasoning effort per request via
reasoning_effort: none|low|medium|high (default medium server-side);
reasoning lands in reasoning_content. Effort none is fast but
arithmetic-fragile (4821*37 garbled); low+ correct. Budget
max_tokens >=1024 for medium/high. Unknown model names are ignored
(HTTP 200); malformed JSON -> 400. Writes /content/neutrino2_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "model": "neutrino-2",
    "messages": [{"role": "user",
                  "content": "Write a Python function is_prime(n) and "
                             "state is_prime(97). Be concise."}],
    "max_tokens": 2048, "temperature": 0, "reasoning_effort": "medium",
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 2048)
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/neutrino2_result.json", "w"), indent=1)
print(ans["choices"][0]["message"].get("content", ""))
