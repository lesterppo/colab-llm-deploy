"""Ask Qwen4-35B-A3B KLX2-IQ2_XXS (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body,
may include tools / image_url parts), otherwise a proven example.
Thinking: exact/format/CJK short answers fine with
chat_template_kwargs={"enable_thinking": false} (battery mode,
49/51 on 2026-12-28); thinking ON for parallel tools + hard math
(both passed thinking-on in spot checks). Reasoning lands in
reasoning_content and counts against max_tokens — budget >=1024.
NOTE: this GGUF has NO MTP head; --spec-type draft-mtp hard-fails
load. Writes /content/qwen4_klx2_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "messages": [{"role": "user",
                  "content": "What is 347*29? Give the final number."}],
    "max_tokens": 1024, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 1024)
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/qwen4_klx2_result.json", "w"), indent=1)
msg = ans["choices"][0]["message"]
print(msg.get("content", ""))
if msg.get("tool_calls"):
    print(json.dumps(msg["tool_calls"], indent=1))
