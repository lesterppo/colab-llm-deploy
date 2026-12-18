#!/usr/bin/env python3
"""Dust-4B text/photo -> Sand3D program worker for Colab T4 (manual VM-side).

WARNING LICENCE: Dust-4B weights (Sandflow/dust-research-v1-4b) are
CC BY-NC 4.0 — research / non-commercial use only. Sand3D library is
Apache 2.0. Do not use generated assets commercially under these weights.

GREEN 2026-12-18: FP16 transformers 5.24.1 (preinstalled), sdpa, greedy,
9/9 programs ran first-try sandboxed. VRAM peak 8,844 MiB, decode
13.1-14.0 tok/s. See docs/dust-4b-deep-test.md.

Usage on the VM:
  pip uninstall -y flash-linear-attention fla   # torch fallback on T4
  # write /content/dust_config.json, one of:
  #   {"text": "A wooden dining chair...", "largest_dimension": 900,
  #    "out": "/content/chair.py"}
  #   {"image": "/content/sofa_iso.png", "largest_dimension": 2320,
  #    "out": "/content/sofa.py"}
  python3 gen.py   # writes the Sand3D program + /content/dust_result.json

Generated programs are UNTRUSTED code: execute only via execute.py
(sandboxed subprocess), never exec in-process.
"""
import json, time

CONFIG = "/content/dust_config.json"
RESULT = "/content/dust_result.json"
REPO = "Sandflow/dust-research-v1-4b"
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def header(largest=None):
    d = {"task": "generate", "lang": "sand3d", "version": "1.x.x",
         "form": "parts", "joints": False}
    if largest:
        d["largest_dimension"] = largest
    return json.dumps(d, separators=(",", ":"))


def make_prompt(n_images=0, text="", largest=None):
    user = header(largest) + "\n\n" + ("\n".join([IMAGE] * n_images)
                                       or text.strip())
    return (f"<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def fit(path):
    from PIL import Image
    rgba = Image.open(path).convert("RGBA")
    img = Image.new("RGB", rgba.size, "white")
    img.paste(rgba, mask=rgba.getchannel("A"))
    w, h = img.size
    size = (max(32, round(w / 32) * 32), max(32, round(h / 32) * 32))
    if size[0] * size[1] > 512 * 512:
        beta = (w * h / (512 * 512)) ** 0.5
        size = (max(32, int(w / beta / 32) * 32),
                max(32, int(h / beta / 32) * 32))
    return img.resize(size, Image.Resampling.LANCZOS)


def main():
    cfg = json.load(open(CONFIG))
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(REPO)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        REPO, dtype=torch.float16, device_map="cuda",
        attn_implementation="sdpa")
    model.eval()
    load_s = time.time() - t0

    largest = cfg.get("largest_dimension")
    if cfg.get("image"):
        im = fit(cfg["image"])
        prompt = make_prompt(n_images=1, largest=largest)
        inputs = proc(text=[prompt], images=[im], return_tensors="pt").to("cuda")
    else:
        prompt = make_prompt(text=cfg["text"], largest=largest)
        inputs = proc(text=[prompt], return_tensors="pt").to("cuda")
    n_in = inputs["input_ids"].shape[1]
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=cfg.get("max_new", 6144),
                             do_sample=False,
                             eos_token_id=proc.tokenizer.eos_token_id,
                             pad_token_id=proc.tokenizer.pad_token_id)
    dt = time.time() - t
    gen = out[0][n_in:]
    program = proc.tokenizer.decode(gen, skip_special_tokens=True)
    out_path = cfg.get("out", "/content/dust_program.py")
    open(out_path, "w").write(program)
    result = {"program": out_path, "chars": len(program),
              "lines": program.count("\n") + 1,
              "output_tokens": int(len(gen)), "latency_s": round(dt, 1),
              "tok_s": round(len(gen) / dt, 2), "load_s": round(load_s, 1),
              "peak_vram_mib": int(torch.cuda.max_memory_allocated() / 1048576),
              "licence": "CC BY-NC 4.0 weights, research/non-commercial only"}
    json.dump(result, open(RESULT, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
