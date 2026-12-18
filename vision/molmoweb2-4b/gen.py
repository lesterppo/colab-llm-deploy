#!/usr/bin/env python3
"""MolmoWeb2-4B screenshot->action worker for Colab T4 (manual VM-side).

GREEN 2026-12-18: FP16 transformers 5.8.1, sdpa, batch 1, greedy.
Grounding 32/32 in-box on synthetic 1280x720 UIs, median 4.8s/action,
VRAM 9,053 MiB after load (torch peak alloc 13,396 MiB).
See docs/molmoweb2-4b-deep-test.md.

Usage on the VM:
  pip uninstall -y flash-linear-attention causal-conv1d   # fla kernel > T4 shared mem
  pip install -q 'transformers==5.8.1' accelerate pillow
  # write /content/molmoweb2_config.json:
  #   {"screenshot": "/content/shot.png", "url": "https://example.com/",
  #    "task": "Find wireless headphones and add them to the cart.",
  #    "history": []}   # optional prior turns, newest screenshot only
  python3 gen.py        # writes /content/molmoweb2_result.json

Format per model card: system prompt literally "molmoweb", user =
screenshot + "\nOn <url>: <task>", reply = thought + <tool_call>
{"name":"computer_use","arguments":{"action":...,"coordinate":[x,y]}}
with coordinates on a 0-1000 grid. Vendor eval uses temp 0.7; the
proven T4 run used greedy.
"""
import json, os, re, time

CONFIG = "/content/molmoweb2_config.json"
RESULT = "/content/molmoweb2_result.json"
REPO = "allenai/molmoweb2_4B"


def main():
    cfg = json.load(open(CONFIG))
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(REPO)
    model = AutoModelForImageTextToText.from_pretrained(
        REPO, dtype=torch.float16, device_map="cuda",
        attn_implementation="sdpa")
    model.eval()
    load_s = time.time() - t0

    shot = Image.open(cfg["screenshot"]).convert("RGB")
    messages = [{"role": "system", "content": "molmoweb"}]
    messages += cfg.get("history", [])
    messages.append({"role": "user", "content": [
        {"type": "image", "image": shot},
        {"type": "text",
         "text": f"\nOn {cfg.get('url', 'about:blank')}: {cfg['task']}"},
    ]})
    text = proc.apply_chat_template(messages, tokenize=False,
                                    add_generation_prompt=True)
    inp = proc(text=[text], images=[shot], return_tensors="pt")
    inp.pop("token_type_ids", None)
    inp = {k: (v.to("cuda", torch.float16) if torch.is_floating_point(v)
               else v.to("cuda")) for k, v in inp.items()}
    n_in = inp["input_ids"].shape[1]
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=cfg.get("max_new", 220),
                             do_sample=False,
                             pad_token_id=proc.tokenizer.pad_token_id)
    torch.cuda.synchronize(); dt = time.time() - t
    reply = proc.decode(out[0][n_in:], skip_special_tokens=True)

    action = None
    m = re.search(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            args = obj.get("arguments", obj)
            if isinstance(args, dict) and "action" in args:
                action = args
        except Exception:
            pass
    result = {"reply": reply, "action": action, "input_tokens": int(n_in),
              "latency_s": round(dt, 2), "load_s": round(load_s, 1),
              "peak_vram_mib": int(torch.cuda.max_memory_allocated() / 1048576)}
    json.dump(result, open(RESULT, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
