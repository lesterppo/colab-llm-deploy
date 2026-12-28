"""Chat client for the Qwen3.8-27B llama-server on 127.0.0.1:18080.
Usage: python3 gen.py "prompt" [max_tokens] [think]"""
import json, sys, urllib.request
prompt = sys.argv[1] if len(sys.argv) > 1 else "What is 17*24? Answer with just the number."
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
think = len(sys.argv) > 3 and sys.argv[3] == "think"
body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
        "max_tokens": n, "chat_template_kwargs": {"enable_thinking": think}}
req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r:
    d = json.load(r)
msg = d["choices"][0]["message"]
if msg.get("reasoning_content"):
    print("[thinking]", msg["reasoning_content"][:2000])
print(msg.get("content"))
print(d.get("timings"))
