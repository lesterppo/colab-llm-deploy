# OXR-1.0 (SoMarkAI) on free Colab T4 — GREEN 2026-12-24

Document parsing: PDF/image → Markdown/JSON with layout bbox. 1.379B params
(Qwen3-0.6B + SigLIP2-NaViT vision), weights 3.0 GB BF16 on HF `SoMarkAI/OXR-1.0`
@ `5dee44e7`, code `SoMarkAI/OXR` @ `b2ee4ac`. Licence: custom Apache-2.0-plus,
free below USD 2M funding AND USD 2M revenue, attribution required.

## Proven route (T4 15,360 MiB sm_75, driver 580.82.07, Python 3.13)
Improved config v3 (`serve_v3.py`): CUDA graphs on, layout on GPU, util 0.82, seqs 16
— page1 1.8 s warm (was 6.7 eager), 60-row table 33 s (was 99), 4-way concurrency 2.0 s
(was 13.2); startup 180 s vs 110 s. Apply `patches/` (contained-duplicate dedupe +
resize interpolation; unit 627/627) to remove code/formula duplication.
1. `hf download SoMarkAI/OXR-1.0 --local-dir /content/models/OXR-1.0` (~22 s)
2. `git clone https://github.com/SoMarkAI/OXR /content/OXR`
3. `pip install vllm==0.25.1 transformers==5.13.1` (~232 s, pulls torch 2.11.0+cu130),
   then `pip install /content/models/OXR-1.0/plugins/vllm`, then `pip install /content/OXR`
4. Layout service on CPU (saves VRAM): `MODEL_PATH=.../layout_analysis/last.pth DFINE_DEVICE=cpu
   uvicorn dfine_la.api:app --app-dir /content/OXR/services/layout_analyze --port 8081`
5. vLLM: see `serve2.py` — key flags `--dtype half --enforce-eager --max-model-len 8192
   --max-num-seqs 8 --gpu-memory-utilization 0.88 --attention-config '{"backend":"TRITON_ATTN"}'
   --port 18080`, env `VLLM_PLUGINS=oxr`. Ready in ~110 s, VRAM 13,985/15,360 MiB.
6. Pipeline: `config.example.yaml` with oxr_model url `http://127.0.0.1:18080/v1` and
   **`max_tokens: 4096`** (see pitfalls), then `oxr serve --config config.yaml --port 8000`.
   Parse: `POST /v1/parse/sync` multipart `file`, `api_key=dummy`, `output_formats=markdown|json`.

## Measured (synthetic ground truth, FP16)
Mixed EN/ZH+table+formula+code 15/15 strings, 9.7 s first / 6.7 s rerun, deterministic;
two-column reading order perfect 4.4 s; chemistry/chart 4.1 s; degraded scan 14/15;
2-page PDF 12.8 s; blank 2.7 s; tiny text down to 15 px clauses all found;
60-row table 60/60 rows+amounts but **99 s** (serial block generation);
4-way concurrency 13.2 s wall, all succeed. Typical 4–10 s/page vs ~1 s hosted.

## Pitfalls
- `--dtype bfloat16` (documented) is refused by vLLM on sm_75: "Bfloat16 is only
  supported on GPUs with compute capability of at least 8.0". Use `--dtype half`;
  quality matched hosted BF16 on the battery.
- Port 8080 is Colab's own app — use 18080 for vLLM.
- Pipeline default `max_tokens: 8192` + `--max-model-len 8192` → every recognition
  call HTTP 400, pipeline returns code 1137. Cap `max_tokens` (4096) or raise model len.
- Transformers-direct route is broken/slow: stock `AutoModelForCausalLM` load fails
  (custom config registration, transformers 5.13.1 and 5.24.1); direct class load works
  (2.76 GB VRAM) but EOS is not honoured (~51 s/crop to max tokens) and whole-page
  eager attention OOMs. Use vLLM.
- All-in-one Docker pins (`numpy==1.26.4` etc.) have no cp313 wheels; install unpinned.
- Known model defects (also hosted): subscript glyphs → ⊗/\boxtimes in formulas and
  chemical equations; code block duplicated as plain text; adjacent picture/stamp
  regions merged into one Picture with text lost.
- Layout `/docs` is 404; health is `/health`. Pipeline parse failure returns
  HTTP 200 with error code 1137, not 5xx.

## Unleash round 2026-12-24 (patches/ now also glyph_repair + vertical_columns + orientation retry)
Quality: compound placeholder repair (H2SO4 etc., rest -> \square), vertical-CJK column
fallback (4/4 exact), upside-down space-starvation retry (spaces restored). Unit 635/635.
Speed ceiling measured: prefix caching/seqs24 no gain; batched-tokens>=8192 or util0.86
OOM-kills engine; ngram speculative = table-heavy profile only (big table -12..16%,
normal page +29..44%). Default stays v3 config.
