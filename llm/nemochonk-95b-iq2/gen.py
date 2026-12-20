"""Smoke gen against serve.py. Raw [INST]...[/INST] format is REQUIRED —
the GGUF embedded chat template echo-loops. Output is [THINK]...[/THINK]answer;
budget >=512 tokens or THINK truncation eats the answer.
Cold first gen is ~3-5x slower (expert cache + page cache warming);
repeat the same prompt to see warm decode before judging speed."""
import json, sys, urllib.request

prompt = sys.argv[1] if len(sys.argv) > 1 else "台灣最高的山是哪一座？海拔大約多少公尺？"
body = json.dumps({"prompt": f"[INST]{prompt}[/INST]", "n_predict": 640,
                   "temperature": 0, "seed": 35028, "cache_prompt": False}).encode()
req = urllib.request.Request("http://127.0.0.1:18080/completion", data=body,
                             headers={"Content-Type": "application/json"})
out = json.load(urllib.request.urlopen(req, timeout=600))
print(out["content"])
print(out.get("timings", {}))
