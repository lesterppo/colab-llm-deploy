"""Ask Uni-Merge-Qwen3.5-9B-General-10in1 Q8_0 (VM-side client, OpenAI-compatible).

Reads /content/gen_config.json if present (a chat-completions body,
may include tools / image_url parts), otherwise a proven example.
Thinking: battery mode is chat_template_kwargs={"enable_thinking": false}
(53/57 exact-graded temp0 on 2026-12-28), but thinking-OFF slips on
multi-digit arithmetic (347*29 -> 10163, 7^100 mod 13 -> 7); all three
arithmetic fails fixed with thinking ON. Use thinking ON for math/agent
work, budget max_tokens >=1024 (reasoning lands in reasoning_content and
counts against it). Writes /content/unimerge9b_result.json.
"""
import json, os, urllib.request

DEFAULT = {
    "messages": [{"role": "user",
                  "content": "What is 347*29? Give the final number."}],
    "max_tokens": 2048, "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": True},
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
cfg.setdefault("max_tokens", 2048)
req = urllib.request.Request(
    "http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(cfg).encode(),
    headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=1800))
json.dump(ans, open("/content/unimerge9b_result.json", "w"), indent=1)
msg = ans["choices"][0]["message"]
print(msg.get("content") or msg.get("tool_calls"))
print(ans.get("timings"))
