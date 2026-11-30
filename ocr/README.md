# Unlimited-OCR on Colab T4 — OCR worker (not a served model)

Batch OCR worker for `baidu/Unlimited-OCR` (3B, MIT, DeepSeek-OCR-2 based)
on a free Colab T4. There is no Ollama recipe for this model: it runs via
native HuggingFace transformers (`UnlimitedOcrForConditionalGeneration`,
transformers >= 5.21) with a file-based job queue — no HTTP server, no
tunnel. The host uploads PDFs + job JSONs, the worker OCRs them on the VM,
the host downloads `/content/ocr_results/`.

Live-tested 2026-12-01: **PARTIAL / GREEN-with-limits** — single-page OCR
is excellent (see `docs/unlimited-ocr-deep-test.md`), but one-shot
multi-page tops out at **3 pages** on a T4, and 16:9 slides OOM in gundam
mode. Read the deep-test doc before promising anything else.

Reusable skill: `ocr/SKILL.md` — the same runbook in skill form, with verified numbers and mode rules.

## Run it

```bash
# 1. Account: rotation file is
#    ~/workspace/goals/arxiv-daily-read-and-test/hidden_files/colab_account_rotation.txt
#    Pool: ppoppo205 -> cyc236es -> kyu008008 -> kyu009009 -> cyc236ha -> back.
#    2026-12-01 used cyc236es (4 sessions). Next: kyu008008 if cyc236es is out of quota.
colab-use-account cyc236es

# 2. Session (isolated registry; PYTHONPATH is REQUIRED, see repo AGENTS.md)
cd ~/workspace/hermes-colab-cli
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"
python3 colab.py new -s unlimited-ocr --gpu T4 --registry-file <workdir>/registry.json --json

# 3. Upload worker + PDFs (flat to /content; parent dirs must exist on the VM)
python3 colab.py upload -s unlimited-ocr --registry-file <workdir>/registry.json \
  ocr/unlimited_ocr_deploy.py /content/ocr_worker.py
python3 colab.py upload -s unlimited-ocr --registry-file <workdir>/registry.json \
  my.pdf /content/my.pdf

# 4. Launch detached, then poll the status file / worker log
python3 colab.py exec_detach -s unlimited-ocr --registry-file <workdir>/registry.json \
  -f ocr/unlimited_ocr_deploy.py
python3 colab.py download -s unlimited-ocr --registry-file <workdir>/registry.json \
  /content/ocr_status.json status.json   # stage: ready when loaded (~2 min)
python3 colab.py download -s unlimited-ocr --registry-file <workdir>/registry.json \
  /content/ocr_worker.log worker.log     # heartbeats every 20s + per-token progress

# 5. Submit a job (upload AFTER the worker is up — it creates /content/ocr_jobs/)
cat > job.json <<'EOF'
{"job_id": "p1", "pdf": "/content/my.pdf", "pages": [0], "dpi": 150,
 "mode": "gundam", "prompt": "<|grounding|>Convert the document to markdown.",
 "max_new_tokens": 4096, "multi": false, "use_chat_template": true}
EOF
python3 colab.py upload -s unlimited-ocr --registry-file <workdir>/registry.json \
  job.json /content/ocr_jobs/p1.json

# 6. Fetch results (poll /content/ocr_results/ with `colab.py ls`, then download)
python3 colab.py download -s unlimited-ocr --registry-file <workdir>/registry.json \
  /content/ocr_results/p1.md p1.md
python3 colab.py download -s unlimited-ocr --registry-file <workdir>/registry.json \
  /content/ocr_results/p1.json p1.json

# 7. Teardown when done — never leave sessions running
python3 colab.py stop -s unlimited-ocr --registry-file <workdir>/registry.json
```

## Job fields

| Field | Meaning |
|---|---|
| `job_id` | Result files are `/content/ocr_results/<job_id>.json` (+ `.md`) |
| `pdf` | VM path, e.g. `/content/my.pdf` |
| `pages` | 0-based page indices |
| `dpi` | Render DPI (150 tested; 100/72 also tried for slides) |
| `mode` | `gundam` = 640px tiles + 1024 global view (default); `base` = single 1024 global view, ~3.2x fewer prompt tokens |
| `prompt` | DeepSeek-OCR vocabulary. Note: all tested prompts yield the same layout-grounded output (`region [x1,y1,x2,y2]text`); "convert to markdown" is NOT honored — see deep-test doc §3 |
| `max_new_tokens` | 4096 covers a dense A4 page; 2048 for slides |
| `multi` | One forward pass over all `pages` (base mode only per vendor). **Max 3 pages on T4** — 4+ OOMs in prefill |
| `use_chat_template` | true (repo chat template just concatenates image + text) |

## Output

- `<job_id>.md`: raw model text — region-labelled lines with boxes, e.g.
  `title [108, 158, 892, 254]Vonoprazan-amoxicillin dual therapy ...`
  Tables come back as `<table>...</table>` with cell text flattened
  (no markdown `|` syntax). Multi-page outputs separate pages with `<PAGE>`.
- `<job_id>.json`: same text + `raw_text`, `detections` (parsed
  `<|det|>` boxes), `prompt_tokens`, `gen_tokens`, `gen_s`, `tok_per_s`,
  `vram_used_mib`, `ok`/`error`.

## Scoring

`ocr/score.py <ocr_md> <gt_txt> [page]` — CER + word recall/precision vs
PyMuPDF ground truth (`gt_*.txt` files use `===== PAGE N =====` separators).
Note the raw CER counts the inline `[x1,y1,x2,y2]` boxes as errors; strip
them first for a text-accuracy CER (deep-test doc §2 reports both).

## Pitfalls (learned live 2026-12-01)

1. **Autocast is mandatory.** The native processor emits float32
   `pixel_values` while the vision tower is bf16; without
   `torch.autocast("cuda", dtype=torch.bfloat16)` the first conv dies with
   `Input type (float) and bias type (BFloat16) should be the same`.
2. **`colab.py exec --code` is IPython, not bash.** One simple command per
   call, `!`-prefixed (`!nvidia-smi ...`). Compounds with `;`, `|`, `>`,
   `$var` fail silently (empty output, no error). Use `!ps aux | head` style
   single commands, or `-f script.sh`. Never `pkill -f ocr_worker` via
   exec — the pattern matches the exec's own command line and kills it.
3. **Uploads 500 when the parent dir doesn't exist on the VM.**
   `/content/ocr_jobs/` only exists after the worker starts — launch first,
   then upload jobs. PDFs go flat to `/content/`.
4. **Free VMs live 20–55 min under load.** 2026-12-01 burned 3 VMs
   (reclaims) + 1 clean stop. Download results incrementally; the worker
   is resumable (model cached ~2 min reload, jobs are idempotent).
   `watchdog.sh` in the test dir checks session + heartbeat and relaunches
   (max 3 attempts) — needs a runtime cron; this VM has no `crontab`.
5. **VRAM grows job-over-job** without `torch.cuda.empty_cache()` after
   each job (6.5GB -> 12.4GB after 9 jobs) until a new larger alloc OOMs.
   The worker frees the cache after every job (v4).
6. **Detections need the raw decode.** `batch_decode(...,
   skip_special_tokens=True, return_detections=True)` always returns `[]`
   — the `<|det|>` markers are stripped before the regex runs.
7. **Session token expiry.** The registry token lives ~1h; `colab.py`
   refreshes on use, but a long idle gap can strand the session — poll
   regularly (heartbeat is every 20s in the log).
