#!/usr/bin/env python3
"""Granite Docling V2 2B batch worker (VM-side, manual — not wired into deploy.py).

Proven on free Colab T4 2026-12-18. Reads /content/docling_config.json:
  {"pages_dir": "/content/pages", "out_dir": "/content/out",
   "prompt": "<doclang>", "max_new_tokens": 4096}
Writes <name>.doclang.txt + <name>.md per page and timings.json.
Status stages -> /content/docling_status.json.

CRITICAL T4 dtype rule: FP32 (default) or BF16 only. FP16 overflows to
"!" garbage on sm_75 (verified live). BF16 runs emulated (12.1 tok/s,
5.5GB peak); FP32 is faster (13-21 tok/s, 9.0GB peak).
Decode MUST use skip_special_tokens=False (DocLang tags are special).
Render PDF pages at 144 DPI before feeding (vendor guidance).
"""
import json, os, subprocess, sys, time, traceback

STATUS = "/content/docling_status.json"

def stage(name, **kw):
    json.dump({"stage": name, "ts": time.time(), **kw}, open(STATUS, "w"))
    print(name, kw, flush=True)

def main():
    cfg = {}
    if os.path.exists("/content/docling_config.json"):
        cfg = json.load(open("/content/docling_config.json"))
    pages_dir = cfg.get("pages_dir", "/content/pages")
    out_dir = cfg.get("out_dir", "/content/out")
    prompt = cfg.get("prompt", "<doclang>")
    max_new = int(cfg.get("max_new_tokens", 4096))
    dtype_name = cfg.get("dtype", "float32")
    assert dtype_name in ("float32", "bfloat16"), "FP16 overflows on T4 - use float32/bfloat16"
    os.makedirs(out_dir, exist_ok=True)
    stage("pip")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "docling-core"],
                   capture_output=True, text=True)
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dtype = getattr(torch, dtype_name)
    stage("load_start", dtype=dtype_name)
    t0 = time.time()
    mid = "ibm-granite/granite-docling-v2-2b"
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(
        mid, dtype=dtype, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    load_s = time.time() - t0
    stage("loaded", load_s=round(load_s, 1),
          vram_load_mib=int(torch.cuda.max_memory_allocated() // 1048576))
    results = {}
    for fn in sorted(os.listdir(pages_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        name = os.path.splitext(fn)[0]
        stage("page", page=name)
        image = Image.open(os.path.join(pages_dir, fn)).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device, dtype=dtype)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        dt = time.time() - t0
        ntok = int(output.shape[1] - inputs["input_ids"].shape[1])
        doclang = processor.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        if processor.tokenizer.eos_token:
            doclang = doclang.removesuffix(processor.tokenizer.eos_token)
        open(os.path.join(out_dir, name + ".doclang.txt"), "w").write(doclang)
        md_err = None
        try:
            from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
            doc = DocLangDocDeserializer().deserialize_str(doclang)
            open(os.path.join(out_dir, name + ".md"), "w").write(doc.export_to_markdown())
        except Exception as e:
            md_err = f"{type(e).__name__}: {e}"[:300]
        results[name] = {"seconds": round(dt, 2), "out_tokens": ntok,
                         "tok_s": round(ntok / dt, 1) if dt else None,
                         "peak_vram_mib": int(torch.cuda.max_memory_allocated() // 1048576),
                         "md_err": md_err}
        json.dump({"load_s": round(load_s, 1), "pages": results},
                  open(os.path.join(out_dir, "timings.json"), "w"), indent=1)
        stage("page_done", page=name, **results[name])
    stage("done", pages=len(results))

if __name__ == "__main__":
    try:
        main()
    except Exception:
        stage("error", tb=traceback.format_exc()[-2000:])
        raise
