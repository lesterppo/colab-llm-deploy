"""Molmo3-4B batch worker — runs ON the Colab VM (not a served model).

Ai2 Molmo3-4B spatial VLM: pointing, counting, segmentation, depth order,
chart/multi-image QA. Self-contained: builds its synthetic test images with
exact ground truth into /content/molmo_images/ if absent, downloads the
skimage coffee photo for real-image tests.
Outputs: /content/molmo_out/results.json + annotated PNGs.
Status: /content/molmo_status.json (stage done/fatal).

ROUTE WARNING (proven 2026-12-08): BF16 ONLY on T4. FP16 loads and text QA
works, but every grounding-head call crashes "value cannot be converted to
type c10::Half without overflow". BF16 passes 12/13; T4 has no BF16 tensor
cores so decode is ~10 tok/s, point/segment query ~4.5-4.9 s, peak VRAM
10,379 MiB. Fallback order in code: bf16 -> nf4 -> int8, each gated by a
grounding smoke test. See docs/molmo3-4b-deep-test.md and README.md here.
"""
import json, math, os, subprocess, sys, time, traceback, urllib.request, io

OUT = "/content/molmo_out"; IMG = "/content/molmo_images"
os.makedirs(OUT, exist_ok=True)
R = {"model": "allenai/Molmo3-4B", "tests": [], "errors": []}

def status(stage, **kw):
    json.dump({"stage": stage, "ts": time.time(), **kw}, open("/content/molmo_status.json", "w"))

def save():
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=2, default=str)


def build_images():
    """Synthetic test images with exact ground truth (shapes/apples/depth/chart)."""
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(IMG, exist_ok=True)
    if os.path.exists(f"{IMG}/ground_truth.json"):
        return
    OUT = IMG
    W, H = 800, 600
    gt = {}
    def font(sz):
        for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
            if os.path.exists(p):
                return ImageFont.truetype(p, sz)
        return ImageFont.load_default()

    # 1) Shapes scene: pointing + counting ground truth (centers in 0-1000 coords)
    img = Image.new("RGB", (W, H), (240, 240, 235)); d = ImageDraw.Draw(img)
    objs = [
        ("red circle",   (150, 150), 60, (220, 40, 40), "ellipse"),
        ("blue square",  (650, 140), 55, (40, 80, 220), "rect"),
        ("green triangle", (400, 320), 70, (40, 170, 70), "tri"),
        ("yellow star",  (170, 470), 45, (240, 200, 30), "ellipse"),
        ("purple diamond", (640, 460), 50, (150, 60, 200), "diamond"),
    ]
    centers = {}
    for name, (cx, cy), r, col, shape in objs:
        if shape == "ellipse": d.ellipse([cx-r, cy-r, cx+r, cy+r], fill=col, outline=(0,0,0), width=3)
        elif shape == "rect": d.rectangle([cx-r, cy-r, cx+r, cy+r], fill=col, outline=(0,0,0), width=3)
        elif shape == "tri": d.polygon([(cx, cy-r), (cx-r, cy+r), (cx+r, cy+r)], fill=col, outline=(0,0,0))
        elif shape == "diamond": d.polygon([(cx, cy-r), (cx+r, cy), (cx, cy+r), (cx-r, cy)], fill=col, outline=(0,0,0))
        centers[name] = [round(cx/W*1000), round(cy/H*1000)]
    img.save(f"{OUT}/shapes.png")
    gt["shapes.png"] = {"centers_1000": centers, "count_shapes": len(objs)}

    # 2) Counting scene: 7 apples (red circles with stem) on a table band
    img = Image.new("RGB", (W, H), (225, 235, 245)); d = ImageDraw.Draw(img)
    d.rectangle([0, 430, W, H], fill=(170, 130, 90))
    apple_xy = [(110,380),(230,400),(350,375),(470,405),(590,380),(700,400),(300,470)]
    for cx, cy in apple_xy:
        d.ellipse([cx-42, cy-42, cx+42, cy+42], fill=(210, 30, 30), outline=(120,0,0), width=3)
        d.line([cx, cy-42, cx+8, cy-62], fill=(90,60,20), width=5)
        d.ellipse([cx+8, cy-66, cx+34, cy-50], fill=(50,160,60))
    img.save(f"{OUT}/apples.png")
    gt["apples.png"] = {"count_apples": len(apple_xy),
                        "centers_1000": [[round(x/W*1000), round(y/H*1000)] for x, y in apple_xy]}

    # 3) Depth scene: three balls, big=near bottom, small=far top (perspective)
    img = Image.new("RGB", (W, H), (200, 220, 240)); d = ImageDraw.Draw(img)
    d.rectangle([0, 380, W, H], fill=(150, 190, 150))  # ground
    balls = [("near ball", (180, 500), 85, (220, 60, 60)),
             ("middle ball", (420, 420), 52, (60, 60, 220)),
             ("far ball", (640, 375), 28, (240, 160, 30))]
    for name, (cx, cy), r, col in balls:
        d.ellipse([cx-r, cy-r, cx+r, cy+r], fill=col, outline=(0,0,0), width=3)
    img.save(f"{OUT}/depth.png")
    gt["depth.png"] = {"order_near_to_far": ["red ball (left, largest)", "blue ball (middle)", "orange ball (right, smallest)"],
                       "centers_1000": {n: [round(x/W*1000), round(y/H*1000)] for n, (x, y), r, c in balls}}

    # 4) Chart scene: bar chart with exact values (OCR/chart QA)
    img = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(img)
    d.text((40, 25), "Quarterly Sales (units)", fill=(0,0,0), font=font(34))
    data = [("Q1", 40, (70,130,200)), ("Q2", 75, (70,180,120)), ("Q3", 55, (240,170,60)), ("Q4", 95, (210,80,80))]
    base = 520
    for i, (label, val, col) in enumerate(data):
        x0 = 110 + i*170; h = val*4
        d.rectangle([x0, base-h, x0+100, base], fill=col, outline=(0,0,0), width=2)
        d.text((x0+18, base-h-42), str(val), fill=(0,0,0), font=font(32))
        d.text((x0+28, base+12), label, fill=(0,0,0), font=font(32))
    d.line([80, base, 760, base], fill=(0,0,0), width=3)
    img.save(f"{OUT}/chart.png")
    gt["chart.png"] = {"values": {k: v for k, v, c in data}, "max": "Q4 (95)", "title": "Quarterly Sales (units)"}

    json.dump(gt, open(f"{OUT}/ground_truth.json", "w"), indent=2)
    print("wrote", sorted(os.listdir(OUT)))

try:
    build_images()
    status("env")
    import torch
    R["gpu"] = torch.cuda.get_device_name(0)
    R["vram_total_mib"] = torch.cuda.get_device_properties(0).total_memory // 2**20
    R["torch"] = torch.__version__
    import transformers
    R["transformers_before"] = transformers.__version__
    if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 2):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.2,<6"],
                       check=True, timeout=900)
        R["transformers_installed"] = True
    status("load_processor")
    from PIL import Image, ImageDraw
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained("allenai/Molmo3-4B", trust_remote_code=True, max_crops=4)

    def try_load(route):
        kw = dict(trust_remote_code=True, attn_implementation="sdpa")
        if route == "fp16":
            return AutoModelForImageTextToText.from_pretrained(
                "allenai/Molmo3-4B", dtype=torch.float16, device_map="cuda", **kw).eval()
        if route == "bf16":
            return AutoModelForImageTextToText.from_pretrained(
                "allenai/Molmo3-4B", dtype=torch.bfloat16, device_map="cuda", **kw).eval()
        from transformers import BitsAndBytesConfig
        if route == "int8":
            qc = BitsAndBytesConfig(load_in_8bit=True)
        else:
            qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForImageTextToText.from_pretrained(
            "allenai/Molmo3-4B", quantization_config=qc, device_map="cuda", **kw).eval()

    model, route_used = None, None
    for route in ["bf16", "nf4", "int8"]:
        try:
            status(f"load_{route}"); t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            model = try_load(route); route_used = route
            # grounding-head smoke gate: FP16 overflowed here on T4 (text QA fine)
            _img = Image.open(f"{IMG}/shapes.png").convert("RGB")
            _msg = [{"role": "user", "content": [{"type": "image"},
                    {"type": "text", "text": "Point to the red circle."}]}]
            _inp = processor.apply_chat_template(_msg, images=[_img], tokenize=True).to("cuda")
            with torch.inference_mode():
                model.generate(**_inp, max_new_tokens=32, do_sample=False,
                               return_dict_in_generate=True)
            R["load_secs"] = round(time.time() - t0, 1)
            break
        except Exception as e:
            R["errors"].append(f"load {route}: {type(e).__name__}: {str(e)[:300]}")
            model = None; route_used = None
            import gc; gc.collect(); torch.cuda.empty_cache()
    if model is None:
        raise RuntimeError("all load routes failed")
    R["route"] = route_used
    R["vram_after_load_mib"] = torch.cuda.memory_allocated() // 2**20
    R["params_b"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 2)
    status("testing", route=route_used)

    gt = json.load(open(f"{IMG}/ground_truth.json"))
    images = {n: Image.open(f"{IMG}/{n}.png").convert("RGB")
              for n in ["shapes", "apples", "depth", "chart"]}
    # real photo (skimage sample, same as model-card examples)
    try:
        url = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.19.3/skimage/data/coffee.png"
        images["coffee"] = Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())).convert("RGB")
        images["coffee"].save(f"{OUT}/input_coffee.png")
        R["coffee_source"] = url
    except Exception as e:
        R["errors"].append(f"coffee download: {e}")

    def ask_inner(name, img_key, prompt, max_new=160, grounding_pts=None):
        img = images[img_key]
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        msg = {"role": "user", "content": content}
        if grounding_pts:
            tag, grounding = processor.encode_document(
                {"type": "points", "coordinates": grounding_pts}, images=[img])
            content[1]["text"] = prompt + " " + tag
            msg["grounding"] = grounding
        inputs = processor.apply_chat_template([msg], images=[img], tokenize=True).to("cuda")
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                 return_dict_in_generate=True)
        secs = time.time() - t0
        ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        doc = processor.decode(ids, out.grounding[0], images=[img])
        rec = {"name": name, "image": img_key, "prompt": prompt,
               "answer_text": doc.get("text"), "multi_modal": doc.get("multi_modal"),
               "secs": round(secs, 2), "new_tokens": int(ids.shape[0]),
               "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20}
        R["tests"].append(rec); save()
        # annotated copy
        ann = img.copy(); d = ImageDraw.Draw(ann)
        for el in doc.get("multi_modal") or []:
            for c in el.get("coordinates") or []:
                if "x" in c and "y" in c:
                    x, y = c["x"], c["y"]
                    d.ellipse([x-14, y-14, x+14, y+14], outline=(255, 0, 255), width=4)
                    d.line([x-20, y, x+20, y], fill=(255, 0, 255), width=3)
                    d.line([x, y-20, x, y+20], fill=(255, 0, 255), width=3)
            for rle in el.get("masks") or []:
                try:
                    import numpy as np
                    mask = processor.rle_to_mask(rle)
                    m = np.asarray(mask)
                    overlay = Image.new("RGBA", ann.size, (255, 0, 255, 0))
                    px = np.zeros((ann.size[1], ann.size[0], 4), dtype=np.uint8)
                    if m.shape == (ann.size[1], ann.size[0]):
                        px[m.astype(bool)] = (255, 0, 255, 110)
                        ann = Image.alpha_composite(ann.convert("RGBA"), Image.fromarray(px)).convert("RGB")
                        d = ImageDraw.Draw(ann)
                    rec.setdefault("mask_pixels", []).append(int(m.sum()))
                except Exception as e:
                    rec.setdefault("mask_errors", []).append(str(e)[:200])
        ann.save(f"{OUT}/annot_{name}.png")
        return rec

    def pts(rec):
        out = []
        for el in rec.get("multi_modal") or []:
            for c in el.get("coordinates") or []:
                if "x_norm" in c:
                    out.append((c["x_norm"] * 1000, c["y_norm"] * 1000, c))
        return out

    def ask(name, img_key, prompt, max_new=160, grounding_pts=None):
        try:
            return ask_inner(name, img_key, prompt, max_new, grounding_pts)
        except Exception as e:
            rec = {"name": name, "image": img_key, "prompt": prompt,
                   "error": f"{type(e).__name__}: {str(e)[:400]}", "pass": False}
            R["tests"].append(rec); R["errors"].append(f"{name}: {rec['error']}"); save()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return rec

    # LIVE: general QA
    ask("live_qa_shapes", "shapes", "Describe this image briefly. How many shapes are there?")
    # 1) Pointing x3
    for obj in ["red circle", "blue square", "green triangle"]:
        rec = ask(f"point_{obj.replace(' ', '_')}", "shapes", f"Point to the {obj}.")
        gx, gy = gt["shapes.png"]["centers_1000"][obj]
        p = pts(rec)
        rec["ground_truth_1000"] = [gx, gy]
        rec["dist_1000"] = round(math.hypot(p[0][0]-gx, p[0][1]-gy), 1) if p else None
        rec["pass"] = bool(p and rec["dist_1000"] <= 120)
    # 2) Counting via pointing
    rec = ask("count_apples", "apples",
              "Point to every apple in the image, then tell me how many apples there are in total.")
    p = pts(rec)
    rec["points_returned"] = len(p)
    rec["ground_truth_count"] = gt["apples.png"]["count_apples"]
    # nearest-GT match rate within 120/1000
    matched = 0
    for gx, gy in gt["apples.png"]["centers_1000"]:
        if any(math.hypot(x-gx, y-gy) <= 120 for x, y, _ in p):
            matched += 1
    rec["gt_apples_matched"] = matched
    rec["pass"] = (len(p) == 7 and matched >= 6)
    # 3) Depth ordering + metric depth at given points
    rec = ask("depth_order", "depth",
              "There are three balls. Which ball is closest to the camera, and which is farthest? "
              "Answer with their colours.")
    rec["ground_truth"] = gt["depth.png"]["order_near_to_far"]
    c = gt["depth.png"]["centers_1000"]
    rec = ask("depth_at_points", "depth", "What is the depth of these points, in metres?",
              grounding_pts=[{"mm_ix": 0, "x_norm": c[k][0]/1000, "y_norm": c[k][1]/1000}
                             for k in ["near ball", "middle ball", "far ball"]])
    rec["ground_truth"] = "near red < middle blue < far orange (relative only; synthetic scene)"
    # 4) Segmentation
    rec = ask("segment_triangle", "shapes", "Segment the green triangle.")
    rec["pass"] = bool(rec.get("mask_pixels"))
    if "coffee" in images:
        rec = ask("segment_cup", "coffee", "Segment the coffee cup.")
        rec["pass"] = bool(rec.get("mask_pixels"))
        ask("point_spoon", "coffee", "Point to the spoon.")
        ask("real_photo_qa", "coffee",
            "Describe this photo. What is in the cup, and what objects are on the table?")
    # 5) Chart QA / OCR
    rec = ask("chart_qa", "chart",
              "What is the title of this chart? Which quarter has the highest sales, and what is its value? "
              "List all four values.")
    rec["ground_truth"] = gt["chart.png"]
    # 6) Multi-image QA
    try:
        imgs = [images["shapes"], images["apples"]]
        msg = {"role": "user", "content": [{"type": "image"}, {"type": "image"},
               {"type": "text", "text": "In which image are there more objects: the first or the second? "
                                        "How many objects are in each?"}]}
        inputs = processor.apply_chat_template([msg], images=imgs, tokenize=True).to("cuda")
        torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False,
                                 return_dict_in_generate=True)
        ids = out.sequences[0, inputs["input_ids"].shape[1]:]
        doc = processor.decode(ids, out.grounding[0], images=imgs)
        R["tests"].append({"name": "multi_image_qa", "image": "shapes+apples",
                           "prompt": msg["content"][2]["text"], "answer_text": doc.get("text"),
                           "multi_modal": doc.get("multi_modal"), "secs": round(time.time()-t0, 2),
                           "peak_vram_mib": torch.cuda.max_memory_allocated() // 2**20,
                           "ground_truth": "second image has more (7 apples vs 5 shapes)"})
    except Exception as e:
        R["errors"].append(f"multi_image: {type(e).__name__}: {str(e)[:300]}")

    R["peak_vram_mib_overall"] = max(t.get("peak_vram_mib", 0) for t in R["tests"])
    import resource
    R["peak_ram_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    save(); status("done", route=route_used)
    print("MOLMO_DONE", route_used, R["peak_vram_mib_overall"])
except Exception:
    R["fatal"] = traceback.format_exc()[-3000:]
    save(); status("fatal")
    print("MOLMO_FATAL"); print(R["fatal"])
