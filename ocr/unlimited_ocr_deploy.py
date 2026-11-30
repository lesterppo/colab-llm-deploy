#!/usr/bin/env python3 -u
"""Unlimited-OCR deploy + OCR worker for Google Colab T4 (free tier) — v4.

Repo home: lesterppo/colab-llm-deploy, ocr/unlimited_ocr_deploy.py.
Live-tested 2026-12-01 (see docs/unlimited-ocr-deep-test.md).

v2 fixes vs v1 (2026-12-01): v1's worker died mid-first-job with no log
(status stuck at "working", process a zombie, cause unknown). v2 adds:
- all logging to /content/ocr_worker.log (flushed) as well as stdout
- a heartbeat thread: every 20s writes status + nvidia-smi util + RAM
- a token streamer that logs generate progress every 50 tokens
  (distinguishes "slow decode" from "stuck")
- PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
- per-job try/except that can never kill the worker loop

v3 fixes vs v2: (a) generate runs under torch.autocast bf16 — without it
the vision conv dies with "Input type (float) and bias type (BFloat16)
should be the same" (the native processor emits float32 pixel_values);
that error + an UnboundLocalError on `torch` in the except clause is what
killed v1; (b) one-retry guard so a failing job cannot spin-loop forever.

v4 fixes vs v3: torch.cuda.empty_cache() + gc.collect() after EVERY job.
Without it the caching allocator's reserved memory grows job over job
(6.5GB model -> 12.4GB after 9 jobs) until a new larger allocation OOMs.
Also: detections are parsed from the raw decode (skip_special_tokens=True
strips <|det|> markers before the regex runs, so that call always gave []).

Stage-gated install -> download -> load -> job loop, status at
/content/ocr_status.json. Jobs: /content/ocr_jobs/<job_id>.json ->
results /content/ocr_results/<job_id>.json (+ .md).
"""
import json
import os
import subprocess
import sys
import threading
import time
import traceback

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

STATUS_FILE = "/content/ocr_status.json"
JOBS_DIR = "/content/ocr_jobs"
RESULTS_DIR = "/content/ocr_results"
MODEL_ID = "baidu/Unlimited-OCR"
LOG_FILE = "/content/ocr_worker.log"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def write_status(stage, detail="", ok=True, extra=None):
    try:
        payload = {"stage": stage, "detail": detail, "ok": ok,
                   "model": MODEL_ID, "ready": stage in ("ready", "working"),
                   "error": "" if ok else detail, "ts": time.time()}
        if extra:
            payload.update(extra)
        with open(STATUS_FILE, "w") as f:
            json.dump(payload, f)
    except Exception as e:
        print(f"status write failed: {e}", flush=True)


def run(cmd, timeout=1200):
    log(f"$ {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    log(f"rc={r.returncode} tail: {(r.stdout + r.stderr)[-400:]}")
    return r


def gpu_stat():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        u, t, p = [x.strip() for x in r.stdout.strip().split(",")]
        return int(u), int(t), int(p)
    except Exception:
        return None, None, None


def ram_stat():
    try:
        d = {}
        with open("/proc/meminfo") as f:
            for l in f:
                if ":" in l:
                    k, v = l.split(":", 1)
                    d[k.strip()] = v.strip()
        total = int(d["MemTotal"].split()[0]) // 1024
        avail = int(d["MemAvailable"].split()[0]) // 1024
        return total - avail, total
    except Exception:
        return None, None


class Heartbeat(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stage = "starting"
        self.detail = ""
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                u, t, p = gpu_stat()
                ru, rt = ram_stat()
                write_status(self.stage, self.detail, extra={
                    "vram_used_mib": u, "vram_total_mib": t, "gpu_util_pct": p,
                    "ram_used_mib": ru, "ram_total_mib": rt})
                log(f"heartbeat stage={self.stage} vram={u}/{t}MiB "
                    f"gpu={p}% ram={ru}/{rt}MiB")
            except Exception as e:
                log(f"heartbeat err: {e}")
            time.sleep(20)


HB = Heartbeat()
FAIL_COUNT = {}


def stage_tier_check():
    r = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    ru, rt = ram_stat()
    log(f"RAM {ru}/{rt} MiB")
    write_status("tier_check", r.stdout.strip())


def stage_install():
    r = run([sys.executable, "-m", "pip", "install", "-q",
             "transformers>=5.21,<6", "pymupdf", "pillow", "accelerate"])
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed rc={r.returncode}: {(r.stdout + r.stderr)[-800:]}")
    r = run([sys.executable, "-c",
             "import transformers; print(transformers.__version__); "
             "from transformers import UnlimitedOcrForConditionalGeneration, "
             "UnlimitedOcrProcessor; print('native UnlimitedOcr OK')"])
    if r.returncode != 0:
        raise RuntimeError("native UnlimitedOcr import failed: " + (r.stdout + r.stderr)[-800:])
    write_status("install", "transformers native UnlimitedOcr import OK")


def stage_acquire():
    from huggingface_hub import snapshot_download
    t0 = time.time()
    path = snapshot_download(MODEL_ID)
    size_gb = sum(os.path.getsize(os.path.join(dp, f))
                  for dp, _, fs in os.walk(path) for f in fs) / 1e9
    log(f"model at {path} ({size_gb:.2f} GB, {time.time()-t0:.0f}s)")
    write_status("acquire", f"model {size_gb:.2f} GB in {time.time()-t0:.0f}s",
                 extra={"model_path": path, "model_gb": round(size_gb, 2)})


def stage_load():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    log("loading processor + model (bf16)...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)
    model = model.cuda().eval()
    load_s = time.time() - t0
    u, t, p = gpu_stat()
    ru, rt = ram_stat()
    log(f"loaded in {load_s:.1f}s, VRAM {u}/{t} MiB, RAM {ru}/{rt} MiB, "
        f"peak CUDA alloc {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    write_status("load", f"loaded in {load_s:.1f}s, VRAM {u}/{t} MiB",
                 extra={"load_s": round(load_s, 1), "vram_used_mib": u,
                        "vram_total_mib": t})
    return processor, model


def render_pages(pdf_path, pages, dpi):
    import fitz
    doc = fitz.open(pdf_path)
    n = len(doc)
    imgs = []
    for p in pages:
        if p < 0 or p >= n:
            raise ValueError(f"page {p} out of range (0..{n-1}) for {pdf_path}")
        pix = doc[p].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
        import io
        from PIL import Image
        imgs.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
        log(f"rendered page {p+1}/{n} at {dpi}dpi -> {imgs[-1].size}")
    doc.close()
    return imgs, n


class ProgressStreamer:
    """Minimal streamer: logs every N generated tokens with elapsed time."""
    def __init__(self, every=50):
        self.every = every
        self.n = 0
        self.t0 = time.time()

    def put(self, value):
        try:
            self.n += len(value)
        except TypeError:
            self.n += 1
        if self.n % self.every < 5 or self.n < 5:
            log(f"generate progress: {self.n} tokens in {time.time()-self.t0:.1f}s "
                f"({self.n/max(time.time()-self.t0, 0.01):.2f} tok/s)")

    def end(self):
        log(f"generate done: {self.n} tokens in {time.time()-self.t0:.1f}s")


def run_job_native(processor, model, job):
    import torch
    t0 = time.time()
    pages = job["pages"]
    dpi = job.get("dpi", 150)
    mode = job.get("mode", "gundam")
    prompt_text = job.get("prompt", "<|grounding|>Convert the document to markdown.")
    max_new = job.get("max_new_tokens", 2048)
    multi = job.get("multi", False)

    imgs, npages = render_pages(job["pdf"], pages, dpi)
    text = ("<image>\n" * len(imgs)) + prompt_text
    if job.get("use_chat_template", True):
        messages = [{"role": "user", "content": (
            [{"type": "image"} for _ in imgs] +
            [{"type": "text", "text": prompt_text}])}]
        try:
            text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
        except Exception as e:
            log(f"chat template failed ({e}); using raw text")
    log(f"job {job['job_id']}: prompt text={text!r}")

    crop = (mode == "gundam")
    inputs = processor(images=imgs, text=text, return_tensors="pt",
                       crop_to_patches=crop)
    prompt_tokens = inputs["input_ids"].shape[1]
    log(f"job {job['job_id']}: {len(imgs)} image(s) mode={mode} "
        f"prompt_tokens={prompt_tokens} max_new={max_new}")
    u, t, p = gpu_stat()
    log(f"pre-generate VRAM {u}/{t} MiB gpu={p}%")
    inputs = {k: v.cuda() if hasattr(v, "cuda") else v for k, v in inputs.items()}
    streamer = ProgressStreamer()
    gen_t0 = time.time()
    # Vendor's documented usage runs under torch.autocast bf16: the native
    # processor emits float32 pixel_values while the vision tower is bf16,
    # and without autocast the first conv dies with
    # "Input type (float) and bias type (BFloat16) should be the same".
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(**inputs, max_new_tokens=max_new,
                             do_sample=False, no_repeat_ngram_size=35,
                             streamer=streamer)
    gen_s = time.time() - gen_t0
    gen_ids = out[0, prompt_tokens:]
    n_gen = len(gen_ids)
    log(f"generate finished: {n_gen} tokens in {gen_s:.1f}s "
        f"({n_gen/max(gen_s, 0.01):.2f} tok/s), peak CUDA alloc "
        f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    try:
        # NOTE: detections must be parsed from the raw decode: decoding with
        # skip_special_tokens=True strips the <|det|>...</|det|> markers
        # before the regex runs, so that call always returns [].
        raw, detections = processor.batch_decode(
            gen_ids.unsqueeze(0), skip_special_tokens=False,
            return_detections=True)
        raw = raw[0]
        detections = detections[0]
        clean = processor.batch_decode(
            gen_ids.unsqueeze(0), skip_special_tokens=True)[0]
    except Exception as e:
        log(f"decode with detections failed ({e}); plain decode")
        clean = processor.batch_decode(
            gen_ids.unsqueeze(0), skip_special_tokens=True)[0]
        raw, detections = "", []
    u, t, p = gpu_stat()
    log(f"job {job['job_id']} done: {len(clean)} chars, VRAM {u}/{t} MiB")
    return {
        "text": clean, "raw_text": raw, "detections": detections,
        "prompt_tokens": prompt_tokens, "gen_tokens": n_gen,
        "gen_s": round(gen_s, 1), "tok_per_s": round(n_gen / max(gen_s, 0.01), 2),
        "total_s": round(time.time() - t0, 1),
        "vram_used_mib": u, "vram_total_mib": t,
        "npages_in_pdf": npages, "pages": pages, "dpi": dpi, "mode": mode,
        "multi": multi, "prompt": prompt_text,
    }


def process_job(processor, model, job_path):
    with open(job_path) as f:
        job = json.load(f)
    jid = job["job_id"]
    FAIL_COUNT[jid] = FAIL_COUNT.get(jid, 0) + 1
    log(f"=== job {jid} (attempt {FAIL_COUNT[jid]}) ===")
    HB.stage, HB.detail = "working", f"job {jid}"
    t0 = time.time()
    log(f"pre-job reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB")
    try:
        result = run_job_native(processor, model, job)
        result["job_id"] = jid
        result["ok"] = True
        result["error"] = ""
    except torch.cuda.OutOfMemoryError as e:
        torch.cuda.empty_cache()
        log(f"job {jid} CUDA OOM: {e}")
        result = {"job_id": jid, "ok": False,
                  "error": f"CUDA OOM: {e}", "total_s": round(time.time() - t0, 1)}
    except Exception as e:
        log(f"job {jid} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
        result = {"job_id": jid, "ok": False,
                  "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}",
                  "total_s": round(time.time() - t0, 1)}
    if not result["ok"] and FAIL_COUNT[jid] < 2:
        log(f"job {jid} failed attempt {FAIL_COUNT[jid]} — leaving in queue for one retry")
        HB.stage, HB.detail = "ready", f"job {jid} failed, will retry once"
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        return result
    # Free the caching allocator's retained blocks after EVERY job (success
    # or fail). Without this, reserved memory grows job over job (6.5GB
    # model -> 12.4GB after 9 jobs) until a new larger allocation OOMs even
    # though the model + one job would fit. Learned live 2026-12-01.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    log(f"post-job cache freed; reserved now "
        f"{torch.cuda.memory_reserved()/2**30:.2f} GiB")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/{jid}.json", "w") as f:
        json.dump(result, f, indent=2)
    if result.get("text"):
        with open(f"{RESULTS_DIR}/{jid}.md", "w") as f:
            f.write(result["text"])
    os.makedirs(f"{JOBS_DIR}/done", exist_ok=True)
    try:
        os.rename(job_path, f"{JOBS_DIR}/done/{jid}.json")
    except Exception as e:
        log(f"could not move job file: {e}")
    HB.stage, HB.detail = "ready", f"job {jid} done ok={result['ok']}"
    log(f"job {jid} done ok={result['ok']} in {result.get('total_s')}s")
    return result


def main():
    import torch
    os.makedirs(JOBS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    HB.start()
    HB.stage, HB.detail = "starting", "worker boot"
    write_status("starting", "worker boot")
    try:
        stage_tier_check()
        stage_install()
        stage_acquire()
        processor, model = stage_load()
    except Exception as e:
        log(f"FATAL: {type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}")
        write_status("fatal", f"{type(e).__name__}: {e}", ok=False)
        return 1
    HB.stage, HB.detail = "ready", "model loaded, watching for jobs"
    write_status("ready", "model loaded, watching for jobs")
    log("ready — watching /content/ocr_jobs/*.json")
    while True:
        try:
            jobs = sorted(f for f in os.listdir(JOBS_DIR) if f.endswith(".json"))
        except FileNotFoundError:
            jobs = []
        if jobs:
            try:
                process_job(processor, model, os.path.join(JOBS_DIR, jobs[0]))
            except Exception as e:
                log(f"process_job outer failure (worker survives): {e}\n"
                    f"{traceback.format_exc()[-1500:]}")
        else:
            time.sleep(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
