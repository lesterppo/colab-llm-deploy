"""Ask Agent-Venus-35BA3B IQ2_M (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body,
may include tools / image_url parts), otherwise a proven example.
Thinking: keep ON for multi-step tool/agent work and hard math
(parallel tool calls + sqrt/cbrt both failed thinking-off, passed
on, 2026-12-28); reasoning lands in reasoning_content and counts
against max_tokens — budget >=1024. For exact/format/CJK short
answers send chat_template_kwargs={"enable_thinking": false}.
Writes /content/agent_venus_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "messages": [{"role": "user",
                  "content": "Check the weather in Tokyo and London. "
                             "Use tools for both."}],
    "tools": [{"type": "function", "function": {
        "name": "get_weather", "description": "Get weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}],
    "max_tokens": 1536, "temperature": 0,
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 1536)
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/agent_venus_result.json", "w"), indent=1)
msg = ans["choices"][0]["message"]
print(msg.get("content", ""))
if msg.get("tool_calls"):
    print(json.dumps(msg["tool_calls"], indent=1))
