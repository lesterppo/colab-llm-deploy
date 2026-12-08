"""LFM3-Audio-2B setup on Colab T4 (VM-side, stage-gated).

LiquidAI LFM3-Audio-2B via transformers trust_remote_code, FP16 - no ComfyUI.
Only pip deps here; weights download inside gen.py's load (57.5 s incl.
download in the 2026-12-08 GREEN test, peak VRAM 3,990 MiB).
Writes /content/lfm3_setup_status.json. Run via exec_detach (deploy_media.py
does this for `--model lfm3-audio`). See docs/lfm3-audio-2b-deep-test.md.
"""
import json
import subprocess
import sys

STATUS = "/content/lfm3_setup_status.json"


def st(stage, **kw):
    d = {"stage": stage, **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


try:
    st("pip", msg="installing soundfile librosa accelerate")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "soundfile", "librosa", "accelerate"],
        capture_output=True, text=True, timeout=900)
    print(r.stdout[-1000:], r.stderr[-1000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip failed rc={r.returncode}")
    import torch
    import transformers
    st("done", ready=True, torch=torch.__version__,
       transformers=transformers.__version__,
       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception as e:
    import traceback
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
