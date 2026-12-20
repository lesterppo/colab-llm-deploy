"""Valen-Decision-1.5-4B batch worker (VM-side, manual route).

Multimodal decision + bbox grounding: text/image in, predicate /
choice / score probabilities + boxes out, one forward pass.
Reads /content/valen_config.json if present:
  {"requests": [{"input": "...", "questions": [...]}, ...]}
(image requests use the model's input_image content parts — see
README). Otherwise runs proven text examples. Writes
/content/valen_result.json + /content/valen_status.json.

T4 load-bearing fixes (proven 2026-12-20, pitfall 30):
- modeling code imports flash_attn unconditionally; flash-attn needs
  sm80+, T4 is sm75. Install a raising stub — SDPA route never calls it.
- Cast ONLY BF16 backbone params/buffers to FP16, FP32 decision/
  grounding heads stay FP32. Whole-model FP16 breaks the heads
  ("expected Float found Half"). FP16-cast 0.103 s/q vs BF16 0.374.
- execution="shared_state" required (bbox rejects "question").
"""
import json, math, os, sys, time

STATUS = "/content/valen_status.json"
RESULT = "/content/valen_result.json"


def status(**kw):
    d = {}
    if os.path.exists(STATUS):
        try:
            d = json.load(open(STATUS))
        except Exception:
            pass
    d.update(kw); d["t"] = time.time()
    json.dump(d, open(STATUS, "w"), indent=1)


def main():
    import torch
    status(phase="start", torch=torch.__version__,
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    try:
        import av  # noqa
    except Exception:
        os.system("pip install -q av 2>&1 | tail -2")
    try:
        import flash_attn  # noqa
        status(flash_attn="present")
    except Exception:
        os.makedirs("/content/stubs/flash_attn", exist_ok=True)
        open("/content/stubs/flash_attn/__init__.py", "w").write(
            "__version__='0.0.0-stub'\n"
            "def __getattr__(name):\n"
            "    def _raise(*a,**k): raise RuntimeError('flash_attn stub called: '+name)\n"
            "    return _raise\n")
        sys.path.insert(0, "/content/stubs")
        status(flash_attn="stub_raising")
    from transformers import AutoModel
    import transformers
    status(transformers=transformers.__version__, phase="loading")
    t0 = time.time()
    model = AutoModel.from_pretrained(
        "Valen-Team/Valen-Decision-1.5-4B", trust_remote_code=True,
        dtype="auto", attn_implementation="sdpa").to("cuda").eval()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    for p in list(model.parameters()) + list(model.buffers()):
        if p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)
    load_s = time.time() - t0
    vram = round(torch.cuda.max_memory_allocated() / 1048576)
    assert vram > 1024, f"VRAM {vram} MiB — model not on GPU"
    status(phase="ready", load_s=round(load_s, 1), vram_mib=vram)

    default = [
        {"input": "A cat is on the sofa.", "questions": [
            {"name": "q", "type": "predicate",
             "instructions": "A cat is present."}]},
        {"input": "Invoice #42 was paid in full yesterday.", "questions": [
            {"name": "q", "type": "choice",
             "instructions": "What is the payment status?",
             "choices": [{"value": "paid", "description": "Paid in full"},
                         {"value": "unpaid", "description": "Not yet paid"},
                         {"value": "refunded", "description": "Refunded"}]}]},
        {"input": "使用者忘記密碼，無法登入帳戶。", "questions": [
            {"name": "q", "type": "predicate",
             "instructions": "使用者有登入問題。"}]},
    ]
    cfg = json.load(open("/content/valen_config.json")) if os.path.exists(
        "/content/valen_config.json") else {"requests": default}
    out = []
    for req in cfg["requests"]:
        t = time.time()
        with torch.no_grad():
            r = model.predict(req, execution="shared_state", temperature=1.0)
        torch.cuda.synchronize()
        out.append({"answers": r["answers"], "dt_s": round(time.time() - t, 3)})
    json.dump({"load_s": round(load_s, 1), "vram_mib": vram, "results": out},
              open(RESULT, "w"), indent=1, default=str)
    status(phase="done", n=len(out))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
