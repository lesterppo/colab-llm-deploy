"""Ask Qwable-9B-Claude-Fable-5 Q8_0 (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body,
may include tools / image_url parts), otherwise a proven example.
Defaults measured 2026-12-28: server runs --reasoning off, so no
override = thinking OFF (clean short answers, 53/57 battery temp0,
agentic suite 9/9 at 168 output tok/solved with card sampling).
chat_template_kwargs={"enable_thinking": true} puts verbose reasoning
in reasoning_content (counts vs max_tokens; arithmetic retest used
729-1497 completion tokens) and fixed the thinking-off arithmetic
fails. Card coding sampling: temp 0.6, top_p 0.95, top_k 20,
repeat_penalty 1.05. Writes /content/qwable9b_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "messages": [{"role": "user",
                  "content": "What is 347*29? Give the final number."}],
    "max_tokens": 2048, "temperature": 0.6, "top_p": 0.95,
    "top_k": 20, "repeat_penalty": 1.05,
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 2048)
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/qwable9b_result.json", "w"), indent=1)
msg = ans["choices"][0]["message"]
print(msg.get("content") or msg.get("tool_calls"))
print(ans.get("timings"))
