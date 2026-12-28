# AGENTS.md — colab-llm-deploy

Instructions for AI agents deploying models on Google Colab GPUs with this
repo. Each modality has a one-command entry point; read the modality
README first, then run it.

## The commands

```bash
# LLM -> public OpenAI-compatible endpoint
python3 deploy.py deploy --model <catalog-key> [--gpu T4] [--session NAME]
python3 deploy.py status --session NAME
python3 deploy.py undeploy --session NAME        # kills procs + stops session

# Image / video / audio -> local file
python3 deploy_media.py generate --kind image --model flux2-klein --prompt "..." [--out DIR]
python3 deploy_media.py generate --kind image --model flux3-klein --prompt "<full scene caption>" [--out DIR]
python3 deploy_media.py generate --kind image --model ideogram46 --prompt '<JSON structured caption>' [--out DIR]
python3 deploy_media.py generate --kind audio --model lfm3-audio --text1 "..." [--text2 "..."] [--style "<system prompt>"] [--out DIR]
python3 deploy_media.py generate --kind audio --model longcat-audiodit2 --text1 "..." [--audio-file ref.wav --caption "<ref transcript>"] [--out DIR]
python3 deploy_media.py generate --kind video --model ltx23 --prompt "..." [--out DIR]
python3 deploy_media.py generate --kind audio --model chatterbox --text1 "..." --text2 "..." [--out DIR]
python3 deploy_media.py generate --kind audio --model yue2 --lyrics "..." --style "..." [--out DIR]
python3 deploy_media.py generate --kind music --model ace-music-flash --caption "..." --lyrics-file lyrics.txt [--duration 240] [--seed 42] [--out DIR]
python3 deploy_media.py status   --session NAME
python3 deploy_media.py undeploy --session NAME

# Web agent -> one computer_use action from screenshot+task (manual VM-side)
# write /content/molmoweb2_config.json, upload vision/molmoweb2-4b/gen.py, run it
# 3D-as-code -> Sand3D program + GLB (manual VM-side; weights CC BY-NC 4.0!)
# write /content/dust_config.json, upload 3d/dust-4b/{gen,execute}.py, run gen then execute
# Document parse -> DocLang + Markdown (manual VM-side; FP32/BF16 only, FP16 overflows!)
# upload page PNGs (144 DPI) + ocr/granite-docling-v2-2b/gen.py, run it, poll /content/docling_status.json

# Cantonese ASR -> Traditional text (manual VM-side; NO language= arg, VAD-gate silence)
# write /content/buzzasr_config.json, upload asr/buzzasr-cantonese/gen.py + WAVs, run it
# Multilingual ASR (EN/Mandarin, NOT Cantonese) -> text+timestamps (manual VM-side; transformers>=5.27!)
# write /content/cohere_transcribe_config.json, upload asr/cohere-transcribe-2/gen.py + WAVs, run it

# Local CPU ASR, no GPU/Colab (EN + 14-lang Cohere Nano; VAD-gate Cohere silence!)
python3 asr/tstt/gen.py setup --model accurate   # or tiny | cohere
python3 asr/tstt/gen.py run --model accurate hello.wav
# Embeddings -> npz + cosine sidecar (manual VM-side; query:/passage: prompts MANDATORY)
# write /content/konan_config.json, upload embedding/konan-embedding-21/gen.py, run it
# Omni embeddings text/image/video/audio -> npz (manual VM-side; audio BF16-only, transformers==5.11.0 exact)
# write /content/wemm_embed_config.json, upload embedding/wemm-embedding-omni-3b/gen.py, run it
# Swarm math -> board vote JSON (manual VM-side; 4 slots, truncation-prone)
# write /content/smolswarm_config.json, upload swarm/smolswarm-9b/{gen,board_harness}.py, run gen.py
# Posed views -> 3D Gaussians + PLY (manual VM-side; fp16patch, first render JIT ~12 min)
# write /content/geogsplat_config.json, upload 3d/geogsplat/gen.py + pytorch3d_stub/, run gen.py

# Decision -> predicate/choice/score probabilities (manual VM-side, no deploy wiring)
# upload decision/aixdecision-4b/{setup,serve,gen}.py to the VM, exec_detach each:
python3 /content/setup.py && python3 /content/serve.py && python3 /content/gen.py
# Nemotron Decision GGUF: decision/nemotron-3.5-decision-8b/{setup,serve,gen}.py (same pattern, /v1/systemone :18080)
# Valen multimodal decision+bbox: decision/valen-decision-1.5-4b/gen.py (batch worker)
# SenseNova decision Q8/Q4 GGUF: decision/sensenova-decision-4b/gen.py (batch worker; ~83min build! poll phase.json only)
# Agentic LLM 30B IQ3: llm/muse-glimmer-1.5-30b-iq3/{setup,serve,gen}.py (max_tokens>=512!)
# 95B MoE IQ2_XXS chonk mmap-streaming: llm/nemochonk-95b-iq2/{setup,serve,gen}.py (raw [INST] only!)
# Qwen4-35B-A3B Strata Compact: llm/qwen4-35b-a3b-strata-compact/{setup,serve,gen}.py (--family + port 18080!)
# Neutrino-2 26.4B 4.8GB fermion runtime: llm/neutrino-2/{setup,serve,gen}.py (pin fermion-research==0.3.43 for SM75, restart VRAM-wait!)
# Agent-Venus-35BA3B IQ2_M multimodal agent GGUF: llm/agent-venus-35ba3b-iq2m/{setup,serve,gen}.py (PLE lazy flags + warm-up prompt mandatory!)
# Qwen4-35B-A3B official KLX2-IQ2_XXS stock llama.cpp: llm/qwen4-35b-a3b-klx2-iq2xxs/{setup,serve,gen}.py (PLE lazy + warm-up; NO MTP head!)
# Qwen-Image-2.1-Turbo Q6_K sd.cpp t2i/edit/alpha: image/qwen-image-2.1-turbo-q6k/{setup,gen}.py (turbo sigmas; NON-COMMERCIAL licence)
# Uni-Merge-Qwen3.5-9B-General-10in1 Q8_0 merge VLM: llm/uni-merge-qwen3.5-9b-q8/{setup,serve,gen}.py (thinking ON for arithmetic!)
# Qwable-9B Claude-Fable-5 distill Q8_0 VLM: llm/qwable-9b-claude-fable-5-q8/{setup,serve,gen}.py (thinking ON for arithmetic, warm-up first!)
# Qwen3.8-27B dense UD-IQ3_XXS + MTP drafter: llm/qwen3.8-27b-ud-iq3xxs/{setup,serve,gen}.py (serve.py 32768 mtp; MTP+64k OOM cliff!)
# Neural tokenizer all routes + MCP + BrainAgent loops: neuro/braintoken-human/ (mcp deps separately!)

# 3D -> trained splat file (Brush Gaussian splatting, not a served model)
python3 3d/brush-lighthouse/deploy_brush.py [--session brush-lighthouse] [--steps 30000] [--out DIR]

# 3D -> generated textured mesh (Hunyuan3D-2.1, single image)
python3 3d/hunyuan3d-2.1/deploy_hunyuan3d.py --image character.png [--out DIR] [--shape-only]

# 3D -> generated textured mesh (Hunyuan3D-2mv front+back shape + 2.1 PBR paint)
python3 3d/hunyuan3d-2mv/deploy_hunyuan3d_mv.py --front front.png --back back.png [--out DIR] [--shape-only]
```

`deploy.py --model auto` detects GPU VRAM via nvidia-smi and picks the
largest fitting recipe. `deploy_media.py --model` picks the pipeline:
`flux2-klein | flux3-klein | buzzasr-cantonese | BuzzASR/cantonese Cantonese ASR batch worker, `asr/buzzasr-cantonese/gen.py`, not served | GREEN 2026-12-19 FP16 transformers 5.24.1 Whisper: peak VRAM 3.13 GiB, RTF 0.174, Yue TTS CER 8.0% (n=19), FLEURS yue n=15 CER 13.0% (vendor 21.29% different subset), Traditional output, no punctuation. **No `language=` arg — prompt baked in** (pitfall 25); code-mixed weak 22.4%, silence single-char hallucination (VAD-gate). MIT. See [asr/buzzasr-cantonese/README.md](asr/buzzasr-cantonese/README.md), [docs/buzzasr-cantonese-deep-test.md](docs/buzzasr-cantonese-deep-test.md) |
| konan-embedding-21 | konantech/Konan-Embedding-21@d4985ca text+page-image embedding batch worker, `embedding/konan-embedding-21/gen.py`, not served | GREEN 2026-12-19 FP16+SDPA sentence-transformers 5.7.0/transformers 5.24.1: peak VRAM 3,745 MiB, own 36-pair EN/繁中 corpus R@1 1.000 all text directions, page/table images mostly 1.000, 256-d truncation lossless. **Prompts `query:`/`passage:` MANDATORY** (no-prompt cross-lingual R@1 0.111); FP16 NaN ≥6k tokens — chunk ≤4-5k (pitfall 26). Hard negatives weak 0.67-0.75. Apache-2.0. See [embedding/konan-embedding-21/README.md](embedding/konan-embedding-21/README.md), [docs/konan-embedding-21-deep-test.md](docs/konan-embedding-21-deep-test.md) |
| smolswarm-9b-q8 | HuggingFaceSwarms/SmolSwarm-9B-GGUF Q8_0 swarm batch worker, `swarm/smolswarm-9b/{gen,board_harness}.py`, not served | GREEN 2026-12-19 llama.cpp b12847 `-ngl99 -c65536 -np4` q8 KV, vendor sampling T1.0/top-p1.0/top-k40: VRAM 9,819 MiB, solo 10/16 vs swarm 11/16 own AIME-style, 5.58x tokens, revision round added nothing (R1 vote already 11/16). **Verbosity truncation dominant, 55/144 capped** (pitfall 27). Apache-2.0. See [swarm/smolswarm-9b/README.md](swarm/smolswarm-9b/README.md), [docs/smolswarm-9b-deep-test.md](docs/smolswarm-9b-deep-test.md) |
| geogsplat | Comedy/GeoGSplat posed-views → 65,536 Gaussians + PLY batch worker, `3d/geogsplat/gen.py` + `pytorch3d_stub/`, not served | GREEN 2026-12-19: bundled input-view PSNR 16.8-32.5, shuffled poses 27.07→14.20 dB, PLY 65,536 verts valid. **BF16 default OOMs T4 — fp16 autocast patch 3.41 s/2.70 GiB recommended** (fp32 9.5 s/3.38 GiB); PyTorch3D replaced by pure-torch knn stub; gsplat 1.5.3 JIT sm_75 692.7 s first render (pitfall 28). Apache-2.0. See [3d/geogsplat/README.md](3d/geogsplat/README.md), [docs/geogsplat-deep-test.md](docs/geogsplat-deep-test.md) |
| muse-glimmer-1.5-30b-iq3 | Meta Muse Glimmer 1.5 30B imatrix IQ3_M GGUF agentic LLM, `llm/muse-glimmer-1.5-30b-iq3/{setup,serve,gen}.py`, text-only ctx8192 | GREEN 2026-12-20 lean llama.cpp build: VRAM 12,851 MiB, decode 6.42 tok/s, tools 12/12, coding 14/14 exec, 10-step agent task 10/10. **max_tokens>=512 or empty content** (pitfall 31). Apache-2.0. See [llm/muse-glimmer-1.5-30b-iq3/README.md](llm/muse-glimmer-1.5-30b-iq3/README.md), [docs/muse-glimmer-1.5-30b-deep-test.md](docs/muse-glimmer-1.5-30b-deep-test.md) |
| nemochonk-95b-iq2 | Mistral 5 Nano 95B-A7B IQ2_XXS GGUF via chonk.cpp v1.2.0 mmap expert streaming, `llm/nemochonk-95b-iq2/{setup,serve,gen}.py`, ctx4096 | GREEN 2026-12-20: peak VRAM ~13,511 MiB, decode median 11.09 short / 14.18 long tok/s (warming), battery 28/32 zero crashes. **Raw `[INST]` only, `-lm mmap` mandatory** (pitfall 32). DMix-Q2_K tier crashes deterministically — do not use. Mistral 5 Ecosystem licence. See [llm/nemochonk-95b-iq2/README.md](llm/nemochonk-95b-iq2/README.md) |
| qwen4-35b-a3b-strata-compact | Qwen4-35B-A3B MoE Strata Compact pack + PLE Q4 table via Strata 0.2.40 q4_lite engine, `llm/qwen4-35b-a3b-strata-compact/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-23: VRAM 14,137 MiB, decode 27.8 tok/s short / 21.0 @2.8k ctx, battery 46/48 exact-graded, needle exact ~16k, vision CPU 3/3 (slow). **`--family qwen4-35b-a3b` mandatory, port 18080 not 8080, `--ple q4`** (pitfall 33). Apache-2.0 model / MIT engine. See [llm/qwen4-35b-a3b-strata-compact/README.md](llm/qwen4-35b-a3b-strata-compact/README.md) |
| nemotron-cascade-3-30b-a3b-g3 | NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (31.58B/~3B active hybrid MoE, OpenMDW-1.1) community G3 expert-quant GGUF 14.62GB, llama.cpp b13598, `llm/nemotron-cascade-3-30b-a3b-g3/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-26 free T4: VRAM 14,305 MiB fully on GPU (no CPU-MoE), decode 53.0 tok/s short / 44.1 @15.9k prompt, prefill ~650 tok/s, battery 58/68 exact-graded as-run (59/68 grader-corrected; math/coding/tools/JSON 10/10, 8/8, 8/8, 6/6), needle exact @31,949 prompt tok, agent v2 9/9. **Temp-0 thinking loops on simple/format/CJK prompts — thinking OFF for those, ON for agent work** (pitfall 40). Vendor SWE/Terminal/GPQA scores not reproduced. See [llm/nemotron-cascade-3-30b-a3b-g3/README.md](llm/nemotron-cascade-3-30b-a3b-g3/README.md), [docs/nemotron-cascade-3-deep-test.md](docs/nemotron-cascade-3-deep-test.md) |
| neutrino-2 | Fermion Research Neutrino-2 26.4B looped Inkling-2-Mini compressed 4.80GB, closed fermion-research 0.3.43 runtime, `llm/neutrino-2/{setup,serve,gen}.py`, ctx32768/65536/131072, Fermion Community License 1.1 ($1M cap) | GREEN 2026-12-28 free T4 (SM75 despite 0.3.8 Ampere+ docs): VRAM 12,481 MiB @32k, peak 14,095, decode 59.7 tok/s structured (33.7 --no-spec, draft head 1.77x), prefill ~846 tok/s @4k, battery 68/69 exact-graded (math/coding/tools/JSON 10/10, 8/8, 8/8, 8/8; 繁中/廣東話 5/6), needle exact @100,030 prompt tok (131k ctx), concurrency 96.1 tok/s @4, Collider agent 4/4. **Pin 0.3.43; restart must wait for VRAM free; effort none garbles arithmetic** (pitfall 41). Vendor 98.8% retention/M5/H100 not reproduced. See [llm/neutrino-2/README.md](llm/neutrino-2/README.md), [docs/neutrino-2-deep-test.md](docs/neutrino-2-deep-test.md) |
| agent-venus-35ba3b-iq2m | inclusionAI/Agent-Venus-35BA3B (Ant Group, Apache-2.0) bartowski imatrix IQ2_M GGUF 25.51GB + mmproj-f16, llama.cpp b13598, `llm/agent-venus-35ba3b-iq2m/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-28 free T4: VRAM 14,295 MiB @32k (14,597 @16k+MTP), RAM used ~2.4-3.4GB (PLE lazy mmap), decode 41.6 tok/s / **53.0 MTP**, prefill ~714-749 tok/s, battery 47/51 exact-graded as-run (48/51 corrected; coding 6/6 exec, tools 7/8, GUI 5/6 point / 6/6 bbox, vision 4/4), needle exact @31,308 tok. **PLE lazy flags mandatory; first prompt 158s cold; thinking ON for parallel tools/math** (pitfall 42). Vendor OSWorld 83.1 not reproduced. See [llm/agent-venus-35ba3b-iq2m/README.md](llm/agent-venus-35ba3b-iq2m/README.md), [docs/agent-venus-35ba3b-deep-test.md](docs/agent-venus-35ba3b-deep-test.md) |
| qwen4-35b-a3b-klx2-iq2xxs | Qwen/Qwen4-35B-A3B official weights KarLexAI KLX2-IQ2_XXS GGUF 22.91GB + mmproj-BF16, llama.cpp b13598, `llm/qwen4-35b-a3b-klx2-iq2xxs/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-28 free T4: VRAM 12,367 MiB @16k / 12,623 @32k, decode 44.5 tok/s short / 47.8 @8.3k / 45.1 @31.3k ctx, battery 49/51 exact-graded (tools 8/8, vision 4/4, GUI 6/6, zh 6/6), needle exact @31,308 tok. Beats Strata Compact every axis; vs Venus IQ2_M faster non-MTP, 1.67GiB less VRAM. **No MTP head in file — draft-mtp hard-fails; PLE lazy + 154s cold warm-up mandatory** (pitfall 46). Apache-2.0. See [llm/qwen4-35b-a3b-klx2-iq2xxs/README.md](llm/qwen4-35b-a3b-klx2-iq2xxs/README.md), [docs/qwen4-35b-a3b-klx2-deep-test.md](docs/qwen4-35b-a3b-klx2-deep-test.md) |
| uni-merge-qwen3.5-9b-q8 | inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1 (10 specialists merged into Qwen3.5-9B) official in-repo Q8_0 GGUF 9.79GB + mmproj-F16, llama.cpp b13598, `llm/uni-merge-qwen3.5-9b-q8/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-28 free T4: VRAM peak 10,251 MiB @32k, decode 25.3 tok/s short / 18.9 @31.3k ctx, prefill 841-953, battery 53/57 exact-graded (coding 8/8 exec, tools 8/8, vision/OCR 4/4, zh 6/6, needle exact @31,297 tok). **Thinking OFF arithmetic fails 3 items, thinking ON fixes all — arithmetic/agent thinking ON** (pitfall 47). Licence Apache-2.0 subject to upstream (MIT Ornith/Sico-GUI; ZoomGain+ConnorYU GRPO no explicit tag). Vendor MATH/GSM8K/MMLU gains not reproduced (no base A/B). See [llm/uni-merge-qwen3.5-9b-q8/README.md](llm/uni-merge-qwen3.5-9b-q8/README.md), [docs/uni-merge-qwen3.5-9b-deep-test.md](docs/uni-merge-qwen3.5-9b-deep-test.md) |
| qwable-9b-claude-fable-5-q8 | empero-ai/Qwable-9B-Claude-Fable-5-GGUF (full-param Qwen3.5-9B fine-tune on Claude Fable-5 + GPT-5.5 terminal traces) Q8_0 GGUF 9.53GB + mmproj-f16, llama.cpp b13598, `llm/qwable-9b-claude-fable-5-q8/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-28 free T4: VRAM peak 10,235 MiB @32k, decode 22.6 tok/s short / 14.4 @31.3k ctx, battery 53/57 exact-graded (= Uni-Merge-9B 53/57 same battery; coding 7/8, tools 8/8, zh 6/6, vision 4/4, GUI 6/6, needle exact @31,297 tok, stability 20/20), agentic-finishing suite 9/9 exec-graded at 167.6 mean output tok/solved, 25/25 native tool calls. **Thinking default OFF on this route contrary to card; thinking ON fixes arithmetic but 3-4x more verbose than Uni-Merge; warm-up mandatory (135s load + 72s first-prompt page-in)** (pitfall 50). Licence Apache-2.0, teacher-trace terms caveat. No vendor benchmarks. See [llm/qwable-9b-claude-fable-5-q8/README.md](llm/qwable-9b-claude-fable-5-q8/README.md), [docs/qwable-9b-deep-test.md](docs/qwable-9b-deep-test.md) |
| qwen3.8-27b-ud-iq3xxs | Qwen/Qwen3.8-27B dense unsloth UD-IQ3_XXS GGUF 10.93GB + mmproj-F16 + MTP drafter Q4_0 1.37GB, llama.cpp b13598, `llm/qwen3.8-27b-ud-iq3xxs/{setup,serve,gen}.py`, ctx32768+MTP recommended | GREEN 2026-12-28 free T4: battery 50/51 exact-graded (coding/tools/vision/zh 6/6,8/8,4/4,6/6), needle exact @31,297 tok, decode MTP-off ~8.7 tok/s, MTP-on 11.7-16.4 real text/code (20.6 counting), VRAM 12,679 MiB off32k / 13,973 on32k. **MTP+64k = CUDA OOM cliff on first request (14,899 loaded); cap MTP at 32k** (pitfall 48). Dense scores above Qwen4 MoE KLX2 (49/51) but ~3-5x slower decode. Apache-2.0. See [llm/qwen3.8-27b-ud-iq3xxs/README.md](llm/qwen3.8-27b-ud-iq3xxs/README.md), [docs/qwen3.8-27b-deep-test.md](docs/qwen3.8-27b-deep-test.md) |
| halos-safety-reasoner-q8 | NVIDIA Halos-Safety-Reasoner (9.41B Qwen3.5-9B VLM, OpenMDW-1.1) driving-simulation safety reviewer, bartowski Q8_0 GGUF + mmproj-f16, llama.cpp b13598, `llm/halos-safety-reasoner-q8/{setup,serve,gen}.py`, ctx49152 | GREEN 2026-12-28 free T4: VRAM 10,507 MiB @49k, load 135s, decode 13-17 tok/s, prefill 450-682, official cyclist pass1 not/not + 00680 confirmed/not, pass2 schema-valid evidence 0 invalid; beyond-example ablations/temporal/degradation/zh-rubric/sampling stable, synthetic 5/7 exact. **Pass-2 label drift + cue-pull: lock pass-1 labels, Q4 degrades verdicts** (pitfall 45). Vendor F1 77.3/75.43 not reproduced. See [llm/halos-safety-reasoner-q8/README.md](llm/halos-safety-reasoner-q8/README.md), [docs/halos-safety-reasoner-deep-test.md](docs/halos-safety-reasoner-deep-test.md) |
| braintoken-human | BAAI BrainToken neural tokenizer, all 4 routes (human/monkey/mouse/behavior) + Brainmu-MCP 17 tools + BrainAgent QC/BCI loops, `neuro/braintoken-human/`, manual VM-side | GREEN 2026-12-25 free T4: peak VRAM 8.68 GiB FP32+autocast; human EEG recon r=0.9922, MEG 0.782, fNIRS 0.927; monkey iEEG 0.9926, mouse calcium 0.9990, behavior ~0.99995; compression 21.3x vs float32 (vendor 115:1 not EEG); MCP ids match direct + C3 select exact; BrainRosetta catalog 112, download AK/SK-gated; NTP negative at 60k tokens, codevec R2=0.235, MLP eyes CV 74.5%; BrainAgent 12/13 blinded, QC 7/7, BCI 10/10. **Install mcp==2.3.0 WITH deps separately** (pitfall 36). Apache-2.0. fMRI untested. See [neuro/braintoken-human/README.md](neuro/braintoken-human/README.md) |
| cohere-transcribe-2 | CohereLabs/cohere-transcribe-2.0 (2.147B) + Nano (0.456B) multilingual ASR batch worker, `asr/cohere-transcribe-2/gen.py`, not served | GREEN 2026-12-25 FP16 transformers 5.27.1: full peak VRAM 4,167 MiB RTF 0.111, Nano 927 MiB RTF 0.062, FLEURS EN WER 3.96/5.65%, Mandarin CER 0.36/3.32%, word timestamps excellent, silence ablation clean. **transformers>=5.27 required (stock 5.24.1 too old); Cantonese NOT supported** (colloquial CER 31.6/25.7%, pitfall 37). Apache-2.0. See [asr/cohere-transcribe-2/README.md](asr/cohere-transcribe-2/README.md) |
| tstt | spelabs-ai/tstt v0.5.0 @25a4f66 C99 CPU ASR engine (MIT), int8 mmap models: Tiny 13M CTC / Accurate 114M TDT / Cohere Nano 456M 14-lang, `asr/tstt/gen.py`, local CPU not Colab | GREEN 2026-12-28 local VM (quota-bound): WER LibriSpeech 50+50 Tiny 4.04/5.36 RTF 0.009, Accurate 2.40/3.80 RTF 0.0146, Cohere Nano 1.97/2.79 RTF 0.055; dirty RAM 12/15/23 MiB; make test PASS, converter byte-identical to release. **Cohere --lang en hallucinates on silence (auto empty) — VAD-gate; release Accurate lacks row sums, gen.py adds them (load 45->1.8ms); Cantonese NOT supported** (pitfall 49). NVIDIA CC-BY-4.0 / Cohere Apache-2.0. See [asr/tstt/README.md](asr/tstt/README.md), [docs/tstt-deep-test.md](docs/tstt-deep-test.md), [docs/tstt-workflow-optimization.md](docs/tstt-workflow-optimization.md) |
| wemm-embedding-omni-3b | tencent/WeMM-Embedding-Omni-3B text/image/video/audio embedding batch worker, `embedding/wemm-embedding-omni-3b/gen.py`, not served | GREEN 2026-12-25: FP16 peak VRAM 6.67 GB (audio BF16 7.06 GB), synthetic retrieval R@1 1.000 all modalities/directions, ablations clean. **transformers==5.11.0 exact + trust_remote_code; vendor torchcodec==0.10.0 pin ABI-broken (use latest); audio BF16-only, FP16 Q-Former crash** (pitfall 38). Vendor MMEB-v3 61.8 not reproduced. Apache-2.0. See [embedding/wemm-embedding-omni-3b/README.md](embedding/wemm-embedding-omni-3b/README.md) |
| ideogram46 | hidream-i1 | ltx23 | ltx23-chain |
minimax-h3 | wan22-5b | chatterbox | lfm3-audio | longcat-audiodit2 | yue2 |
minimax-music3 | ace-music-flash | whisper`; prompts, sizes, lyrics, and TTS text go
through `/content/gen_config.json` so gen scripts never guess.

Modality guides: [image/README.md](image/README.md),
[video/README.md](video/README.md),
[audio/README.md](audio/README.md),
[3d/README.md](3d/README.md) (Hunyuan3D generators, lighthouse training, Zanjic church,
and the standalone viewer builder).
LLM details below.

## Proven on T4 — 3D (live-tested 2026-11-04; Hunyuan3D-2.1 + 2mv added 2026-12-05)

| Recipe | What it does | Result |
|---|---|---|
| hunyuan3d-2.1 | Tencent Hunyuan3D-2.1 single-image → shape mesh → PBR paint, sequential processes on free T4 | GREEN 2026-12-05 (kyu008008): shape 216,543 verts/433,170 faces, peak VRAM 7,916 MiB, gen 267.8 s @50 steps/octree 384/seed 1234; paint 40k remesh, 6 views @512, texture 2048, peak 13,271 MiB, 104.2 s; GLBs parsed + previews eyeballed front/3-4/back. Single-image only (multi-view = 2mv, 2.0 family). One quality delta: Lanczos 4× instead of RealESRGAN (basicsr unbuildable on py3.13). Wrapper assembled from proven stage scripts, not re-run as wrapper. See [3d/hunyuan3d-2.1/README.md](3d/hunyuan3d-2.1/README.md) — CPU-RAM OOM on model load (fp32 CPU instantiate, 11.6 GB anon vs 12 GB cgroup) is the main pitfall; mmap + CUDA-instantiate/device_map fixes are in the drivers, do not remove them. |---|
| hunyuan3d-2mv | Tencent Hunyuan3D-2mv front+back multi-view shape -> Hunyuan3D-2.1 PBR paint hybrid, sequential processes on free T4 | GREEN 2026-12-05 (kyu110110): shape 202,551 verts/405,180 faces, peak VRAM 5,802 MiB, gen 237.2 s @50 steps/octree 380/guidance 5.0/seed 1234; paint 40k remesh, 6 views @512, texture 2048, peak 13,268 MiB, 108.2 s; GLBs parsed + proper z-buffer renders eyeballed front/3-4/side/back. Head-to-head vs 2.1 single-image (same character): back geometry correct (no mirrored hat windows, coat pockets centered) where 2.1 hallucinated; 2.1 front face/detail still better; shape stage lighter/faster (1.1B vs 3.3B). Rembg MUST be one process per image (second image in one process OOM-killed at 11.69 GB anon). Wrapper assembled from proven stage scripts, not re-run as wrapper. See [3d/hunyuan3d-2mv/README.md](3d/hunyuan3d-2mv/README.md). |
| brush-lighthouse | Brush 0.3.0 trains a synthetic lighthouse-island splat (48 train + 8 val views, generated on the VM) | GREEN at 30,000 steps: 320.6 s train, 123,025 points, mean val PSNR 18.59 dB. One-kick wrapper's VM scripts re-tested the same evening at 4,000 steps: setup ready in 51 s, train ready, mean PSNR 16.42 dB, PLY verified. See [3d/brush-lighthouse/README.md](3d/brush-lighthouse/README.md) for the two Brush pitfalls that must not be re-learned (small-PNG "early eof", missing Vulkan ICD) and for the wrapper's live-test status. |
| zanjic-church | Same pipeline on the Žanjic island monastery | NOT GREEN: 30,000 steps rc=0 in ~8 min, 266,426 points, but mean val PSNR 12.98 dB, foggy eval renders — a low subject over a huge flat sea disc. Shipped viewer uses the procedural reconstruction (up to 327,377 points). See [3d/zanjic-church/README.md](3d/zanjic-church/README.md). |
| viewer (standalone) | Phone-proof splat viewer HTML for any scene | GREEN on the user's phone 2026-11-04 after four CDN versions failed: three.js + Spark embedded as base64 blob modules (with the three.core.js → three-core rewrite), classic-script error handling naming the failing step, splat URL load with embedded fallback. Build with `python3 3d/viewer/build_standalone.py --ply scene.ply --out scene.html`. Single-file ceiling ~100 MB (115 MB rejected, HTTP 413); rapid uploads hit HTTP 429. See [3d/viewer/README.md](3d/viewer/README.md). |

## Prerequisites

- `lesterppo/hermes-colab-cli` installed and authenticated
  (`python3 colab.py whoami` works). `deploy.py` shells out to it.
- Override the CLI path with `COLAB_PY=/path/to/colab.py` if needed.
- A Colab account with GPU quota. Free tier: ~3-8 GPU sessions/day/account,
  **one GPU session at a time**. If `new` fails with 503/`outcome:2`, the
  account's daily quota is exhausted — switch account
  (`colab-use-account <name>`) or wait, do not retry-loop.

## How it works (so you can debug it)

1. `deploy.py` (host): `colab.py new` → uploads `deploy_llm.py` +
   `models.json` + generated `/content/deploy_config.json` → `exec_detach`
   → polls `/content/deploy_status.json` until `ready:true`/`fatal` →
   `tunnel_discover` → smoke test.
2. `deploy_llm.py` (VM driver, stdlib-only): 6 stage-gated stages, each
   writing `/content/deploy_status.json`
   (`stage, ready, backend, model, port, tunnel_url, error, log_tail`):
   tier_check → install (pinned versions) → tunnel egress preflight (30s,
   BEFORE any download) → acquire_model → serve (health-gated) →
   cloudflared tunnel + watchdog. Tunnel URL also lands in
   `/content/api_url.txt` and `/content/tunnel.log`.
3. `models.json`: recipe catalog. `model_ref` is the engine's real tag —
   always use it for smoke tests, never the catalog key.

## Proven on T4 (live-tested 2026-10-04, kyu008008)

| Recipe | Model | Result |
|---|---|---|
| qwen2.5-7b-q4 | qwen2.5:7b-instruct-q4_K_M | GREEN, ~6 min end-to-end |
| qwen2.5-14b-q4 | qwen2.5:14b-instruct-q4_K_M | GREEN via `--model auto` (15.0GB detected) |
| gemma4-12b-q4 | gemma4:12b | GREEN, ~6 min |
| qwen3.5-9b-q4 | qwen3.5:9b | GREEN, ~10 min |
| mimo-v2.6-9b-q4 | hf.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF:Q4_K_M | GREEN — Ollama pulls `hf.co/` GGUF refs directly |
| qwen3-vl-8b-q4 | qwen3-vl:8b-instruct | GREEN 2026-10-09 — first vision-language recipe; vision describe-test 12s, no reasoning leak, 11.5/15.4GB VRAM (kyu008008) |
| saluki-27b-iq2 | ConwayResearch/Underdog-Saluki-27B-1.0 (IQ2-mix) | GREEN 2026-10-11 — **new `llamacpp` backend** (llama.cpp b11552 + cudart bundle; VRAM 8.6–8.9/15.4GB); tool calling verified (well-formed `tool_calls`, the post's headline claim), reasoning 8.2 tok/s (cyc236hk). Deep test same day: ctx 32768 fits (10.4/15.4GB), tool suite 5/6, reasoning 11/12, needle 3/3 @21.6k tok — see [docs/saluki-27b-deep-test.md](docs/saluki-27b-deep-test.md) |
| inkling-2-mini-iq3 | thinkingmachines/Inkling-2-Mini (UD-IQ3_XXS, 11.66GB) | GREEN 2026-11-24 — **llama.cpp bumped b11552 → b12669** (inkling2_loop needs ≥b12600; b11552 fails `unknown model architecture: 'inkling2_loop'`). Deep test @ctx16384: tool 5/6, reasoning **12/12**, needle 2/2 @10.3k/13.1k, ZH 3/3, decode 23.6 tok/s, VRAM 14.0/15.4GB; vision describe-test correct via mmproj F16 (manual `--mmproj`, driver has no mmproj support). See [docs/inkling-2-mini-deep-test.md](docs/inkling-2-mini-deep-test.md). **Q3_K_XL (13.63GB) FAILED on T4**: CUDA OOM crash mid-test (~475 MiB headroom). **ctx 32768 OOMs at load** — 16384 is the T4 max for this file. Agentic test same day (kyu009009): **13/14 corrected** — multi-step tool loops 3/3, error recovery 2/2, code agent 2/3 (bug-fix task failed twice, systematic — see doc), planning 2/2, memory 1/1, tool discipline 2/2, belief update 1/1; harness `inkling-2-mini-agentic-test.py`. See [docs/inkling-2-mini-agentic-test.md](docs/inkling-2-mini-agentic-test.md). Extensive agentic test same day (cyc236es): **39/41 corrected** (36/41 as-run) — tool loops 7/7, error recovery 4/5, code 9/10 (state-the-fix variant fixes the probe bug; remaining fails are loop-termination, not fixing), planning 6/6, memory 3/3, discipline 4/4, belief 3/3, long-context 3/3; harness `inkling-2-mini-agentic-test-ext.py`. See [docs/inkling-2-mini-agentic-test-ext.md](docs/inkling-2-mini-agentic-test-ext.md). |
| occ-4b-q8 | occ-ai/OCC-4B-GGUF OCC-4B-Q8_0.gguf + mmproj F16 | GREEN 2026-12-08 — Qwen3.5-4B tool-use fine-tune (Apache 2.0), official GGUF 4.61GB + mmproj 0.67GB, llama.cpp b12669 `--reasoning off -c 16384`, manual serve with `--mmproj` (driver has no mmproj support). Peak VRAM 6,095/15,360 MiB, decode ~39.7 tok/s, TTFT 0.141s; tools 4/6 (forced `tool_choice` IGNORED), reasoning 4/8 as-run @256 tok (6/8 likely — budget ≥512), needle 2/2 @9.5k/13.2k, ZH 3/3, vision 4/4. Hit the libcuda CPU-fallback trap live — see pitfall 16. See [docs/occ-4b-deep-test.md](docs/occ-4b-deep-test.md) |
| radar-32b-q3 | mradermacher/RaDaR-32B-GGUF RaDaR-32B.Q3_K_S.gguf (13.40 GiB) | GREEN 2026-12-10 — RaDaR 32B rare-disease reasoning LLM (sczzz/RaDaR-32B, Apache-2.0, R1-Distill-Qwen-32B init; BF16 ~65.5GB does not fit T4, community static GGUF, no i1 repo). llama.cpp b12669 `-c 8192` + q8_0 KV cache via new recipe `llama_args` driver field (load-bearing at this size). VRAM 14,855/15,360 MiB (505 MiB headroom — single slot, do not raise ctx/parallel; Q2_K 11.47 GiB fallback), decode 5.8 tok/s. Synthetic vignettes, no system prompt: battery #1 Wilson/Fabry/AIP rank-1; battery #2 (2026-12-10/11) VEXAS/anti-NMDA-R/POEMS/Chinese Erdheim-Chester/paediatric HLH rank-1, common-disease negative controls calibrate (no rare-disease forcing), but dominant failure is reasoning-loop truncation (3/11 no final list; temp 0 worsens it, incomplete-data probe overconfident with zero hedging); battery #3 (2026-12-11, n=1/cell) anti-loop sampling + top-5 prompt is the working fix (IDA loop 8-gram x43→x3, combo Wilson/VEXAS/trimmed-Fabry rank-1; long history NOT fixed by any serving knob — trim prompt ≤~2k tok). **Recommended request config is machine-readable in the recipe's `recommended_request` field** (top-5 template, temp 0.6/top_p 0.95, repeat_penalty 1.1 + DRY combo, max_tokens 6144; informational — deploy.py smoke test does not apply it). Traces 3.5k–5.4k tok (~10–15 min/case — batch tool, not interactive). **Q3_K_S is far below the trial BF16 — degraded accuracy expected.** Tunnel 403/429 from agent VM egress, unverified from residential. Harnesses in [llm/radar-32b/](llm/radar-32b/). See [docs/radar-32b-deep-test.md](docs/radar-32b-deep-test.md) |
| nanbeige43-3b-q8 | Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q8_0.gguf | GREEN 2026-12-12 — looped-transformer agent model (3B non-embedding/4.17B total, Apache 2.0), official GGUF 4.43GB, llama.cpp b12669 `-c 32768` + q8_0 KV via `llama_args` (load-bearing: looped KV 176 KiB/token f16). Peak VRAM 7,053/15,360 MiB, decode 29.2 tok/s; tools 5/6 (forced `tool_choice` IGNORED), reasoning 8/8, needle 2/2 @6.4k/18.9k, ZH 3/3, code 2/2. Empty `<think></think>` prefix in content when thinking off — strip before strict JSON parsing. See [docs/nanbeige43-3b-deep-test.md](docs/nanbeige43-3b-deep-test.md) |
| zaya15-8b-q4 | prithivMLmods/ZAYA1.5-8B-Diffusion-GGUF Zyphra-ZAYA1.5-8B-Diffusion.Q4_K_M.gguf | GREEN 2026-12-12 (tool parsing PARTIAL) — Zyphra 8.8B MoE/1.3B active + diffusion draft heads (Apache 2.0), community GGUF 5.61GB, stock llama.cpp b12669 `-c 16384`, autoregressive only (diffusion speedup needs Zyphra vLLM images). Peak VRAM 6,225/15,360 MiB, decode ~73 tok/s, reasoning 7/8, needle @10.6k PASS, ZH 3/3. **WARNING: tools 1/4 parsed** — `<zyphra_tool_call>` variants leak as raw text through the jinja parser; do NOT use for agent tool loops. See [docs/zaya15-8b-diffusion-deep-test.md](docs/zaya15-8b-diffusion-deep-test.md) |
| minicpm5-15b-a25b-q4 | openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf | GREEN 2026-12-18 — sparse MoE agent/coding (15B total/2.5B active, Apache 2.0), official GGUF 9.12GB, llama.cpp **b12847** `-c 32768 --min-p 0` (pin bumped b12669→b12847 for this arch; other llamacpp recipes not retested on b12847). Peak VRAM 9,767/15,360 MiB @32k, decode ~88–91 tok/s; tools **11/12 thinking-ON vs 6/12 off** (keep thinking on for tool use), forced `tool_choice` IGNORED, reasoning 10/10, ZH 5/5, code 4/4, needle 2/2 @7k/30k. Frozen agent/scorer only, not a training base. Wrapper from proven manual route, not re-run as wrapper. See [docs/minicpm5-15b-a25b-deep-test.md](docs/minicpm5-15b-a25b-deep-test.md) |
| nemotron-3.5-bolt-e4b-q4 | nemotron-3.5-bolt:e4b-q4_K_M | VM-side GREEN 2026-10-25, tunnel RED — NVIDIA Bolt E4B (Gemma 4 E4B base, 8B/4B eff, 7.9GB Ollama build, ctx8192 variant, VRAM 7,861/15,360 MiB, "What is 2+2?" → "The answer is four."). **Requires Ollama ≥0.40.10** (driver bumped 0.35.1→0.40.11; 0.35.1 fails the pull with HTTP 412). Two fresh trycloudflare subdomains both returned Cloudflare 403 "Your request was blocked" from this VM's egress while the tunnel process was healthy — so this recipe is NOT marked `proven_t4` until a tunnel smoke test passes; if you see the same 403, test the URL from a non-datacenter network before blaming the model. |

## Proven on T4 — media + vision batches (live-tested 2026-12-08, 2026-12-12)

| Recipe | What it does | Result |
|---|---|---|
| flux3-klein | FLUX 3 Image Klein distilled t2i/edit, ComfyUI 0.41.1 + GGUF UD-Q4_K_XL + INT8 Qwen3-VL-4B encoder (ungated KoalaNation mirror) | GREEN: 1024×1024, 16 steps, cfg 1.0, 235–245 s/image, peak VRAM 11,809 MiB; typography 10/10, counting 10/10, Chinese neon 茶餐廳/凍檸茶 exact. Edit via ReferenceMultiLatent 550–565 s, peak 8,801 MiB — forceful target-scene prompt 9/10 vs polite edit instruction 2/10; edit NOT wired into deploy_media.py (manual gen_config `edit_image`). No prompt upsampler — full scene captions required. See [docs/flux3-klein-deep-test.md](docs/flux3-klein-deep-test.md) |
| lfm3-audio | LFM3-Audio-2B FP16 transformers trust_remote_code: TTS/ASR/speech-to-speech/interleaved/tool-call | GREEN: load 57.5 s incl. download, peak VRAM 3,990 MiB, TTS RTF ~0.92, ASR RTF 0.185, S2S QA 10/10, tool call exact (native XML). deploy_media wires TTS only (--text1/--text2/--style); ASR/S2S/interleaved via manual gen_config `mode`. RTF ~0.9–1.1 = no streaming headroom; currency normalization weak; Chinese TTS imperfect. See [docs/lfm3-audio-2b-deep-test.md](docs/lfm3-audio-2b-deep-test.md) |
| molmo3-4b | Ai2 Molmo3-4B spatial VLM batch worker (pointing/counting/segmentation/depth/chart QA), `vision/molmo3-4b/molmo_driver.py`, not served | GREEN **BF16 only**: 12/13 (pointing dist 2.8–45.9/1000, counting 7/7, masks exact, chart exact; metric depth −1.0 unmeasurable on synthetic scene), peak VRAM 10,379 MiB. **FP16 breaks grounding heads** (`c10::Half` overflow) though text QA works — never load FP16 on T4. Decode ~10 tok/s (no BF16 tensor cores). See [vision/molmo3-4b/README.md](vision/molmo3-4b/README.md), [docs/molmo3-4b-deep-test.md](docs/molmo3-4b-deep-test.md) |

| molmoweb2-4b | Ai2 MolmoWeb2-4B visual web agent batch worker (screenshot+task → computer_use action), `vision/molmoweb2-4b/gen.py`, not served | GREEN 2026-12-18 FP16 transformers 5.8.1 (stock Qwen3.5 arch — unlike Molmo3 BF16-only): grounding 32/32 in-box synthetic UIs, trace 4/5 (repeat-action loop on unchanged page), median 4.8s/action, VRAM 9,053 MiB load / 13,396 peak alloc, ctx cap ≤16k input. No live-web test. See [vision/molmoweb2-4b/README.md](vision/molmoweb2-4b/README.md), [docs/molmoweb2-4b-deep-test.md](docs/molmoweb2-4b-deep-test.md) |
| dust-4b | Sandflow Dust-4B text/photo → editable Sand3D Python → GLB, `3d/dust-4b/{gen,execute}.py`, not served. **Weights CC BY-NC 4.0 — research/non-commercial only** | GREEN 2026-12-18 FP16 transformers 5.24.1: 9/9 programs ran first-try sandboxed, largest-dim error 0–0.7% on 5/9, peak VRAM 8,844 MiB, 13.1–14.0 tok/s, sofa-class 172–216s. Generated code untrusted — execute.py sandbox only. See [3d/dust-4b/README.md](3d/dust-4b/README.md), [docs/dust-4b-deep-test.md](docs/dust-4b-deep-test.md) |
| wemm-video-2b | Tencent WeMM-Video-2B video+audio understanding batch worker, `vision/wemm-video-2b/gen.py`, not served | GREEN 2026-12-18 FP16 sdpa: battery 18/20 synthetic, audio WER 0.0, muted ablation no hallucination, peak VRAM 6,372 MiB, 0.64s/clip. **transformers==5.2.0 pin + cast 56 BF16 audio-qformer params FP16** (pitfall 23). Synthetic only. See [vision/wemm-video-2b/README.md](vision/wemm-video-2b/README.md), [docs/wemm-video-2b-deep-test.md](docs/wemm-video-2b-deep-test.md) |
| chronos-3-large | Amazon Chronos-3-large time-series forecasting batch worker, `forecast/chronos-3-large/gen.py`, not served | GREEN 2026-12-18 FP16 chronos-forecasting==3.0.0: peak VRAM 3.10GB, 0.25s/series, intervals calibrated post-cutoff OOS, direction weak/no strategy edge, covariate RMSE 7.92->2.05. **`cross_learning=False` mandatory** (pitfall 21). See [forecast/chronos-3-large/README.md](forecast/chronos-3-large/README.md), [docs/chronos-3-large-deep-test.md](docs/chronos-3-large-deep-test.md) |
| hy-mt3-1.8b | Tencent Hy-MT3-1.8B dedicated MT (102 langs incl Cantonese) batch worker, `translation/hy-mt3-1.8b/gen.py`, not served | GREEN 2026-12-18 Q8_0 llama.cpp b12847: VRAM 2,517 MiB, 80.4 tok/s, chrF++ HK->EN 69.9/medical zh->EN 72.3/Cantonese->EN 60.0, numbers 27/27; weak medical EN->zh. cudart+libcuda LD_LIBRARY_PATH or silent CPU (pitfall 22). See [translation/hy-mt3-1.8b/README.md](translation/hy-mt3-1.8b/README.md), [docs/hy-mt3-1.8b-deep-test.md](docs/hy-mt3-1.8b-deep-test.md) |
| unlimited-svg | Baidu Unlimited-SVG image->editable SVG batch worker, `svg/unlimited-svg/gen.py`, not served | GREEN 2026-12-18 BF16-emulated eager transformers==4.46.3: valid XML 7/7, raster 0/7, SSIM 0.79-0.99, text exact, peak VRAM 8,879 MiB, 20-83s/image. Header-rewrite + chunked SAM attention patches load-bearing (pitfall 24). See [svg/unlimited-svg/README.md](svg/unlimited-svg/README.md), [docs/unlimited-svg-deep-test.md](docs/unlimited-svg-deep-test.md) |
| ideogram46 | Ideogram 4.6 Dev t2i/edit, ComfyUI master + molbal GGUF fork, Q4_K_M transformer + INT8 Qwen3-VL-8B encoder (ungated mirrors) | GREEN 2026-12-12: 1024×1024, 12 steps, no CFG, 410 s/image, peak VRAM 14,695 MiB, RAM 11.25GB (near cgroup). Typography 10/10, JSON layout 10/10, edit 9/10, counting 8/10, **CJK text total failure 4/10** (FLUX 3 exact). Prompt must be hand-written JSON structured caption (magic-prompt LoRA gated); edit NOT wired into deploy_media.py (manual gen_config `edit_image`). Non-commercial licence (<US$1M revenue). See [docs/ideogram46-deep-test.md](docs/ideogram46-deep-test.md) |
| ace-music-flash | ACE Music v1 Flash full-song caption+lyrics (source install uv pytorch+vllm, lm-int8 + DiT + decoder) | GREEN 2026-12-13: full 239s Cantonese song x2 seeds 9/10, EN/Mandarin/instrumental/style 8-9/10, peak VRAM 13,387 MiB, 48kHz stereo. **Stock code fails on T4** — lm.py hardcodes vLLM bfloat16 (cc7.5 rejects); setup.py patches to float16 idempotently. RTF ~1.8 gen-only / ~2.8 wall; float peaks >1.0, gen.py peak-normalizes. ACE community licence (>US$500k revenue separate licence). See [docs/ace-music-v1-flash-deep-test.md](docs/ace-music-v1-flash-deep-test.md) |
| longcat-audiodit2 | Meituan LongCat-AudioDiT2-NAR-3.5B dmdr diffusion TTS + voice cloning, BF16 + half VAE, transformers 4.57.3 | GREEN 2026-12-12: peak VRAM 8,214 MiB, warm RTF 0.07–0.19 (6–10× faster than LFM3), clone EN/ZH transcripts exact, ZH TTS 8/10, **EN normalization 3/10** (no text normalization — spell numbers out). MIT licence. **transformers pin <5 load-bearing** (5.24.1 → NaN/noise); FP32 load OOMs T4. deploy_media wires TTS + cloning (--audio-file + --caption). See [docs/longcat-audiodit2-deep-test.md](docs/longcat-audiodit2-deep-test.md) |

| repixel | juansebsol/re-pixel v0.5.0 AI image upscaling/restoration CLI (Rust, Burn/wgpu-Vulkan + Candle CPU), `image/repixel/deploy_repixel.py`, not served | GREEN 2026-12-24 free T4: 8/10 models run (general/art CPU by design; photo DAT2/photo-faster/web-photo/text/faces/compression GPU, peak VRAM 4.0GB, install ~65s/1.1GB); fine-detail/dust/colorize refused on Linux (+12GB<16GB gate), patched HEAD installs fine-detail but tile unfinished in 520s. **Crafted Vulkan ICD must point at libEGL_nvidia.so.0** (pitfall 35). Batch per CLI call (autotune repeats per process). MIT/Apache-2.0 code, per-model licences. See [image/repixel/README.md](image/repixel/README.md) |
| qwen-image-2.1-turbo-q6k | Qwen-Image-2.1-Turbo 8-step t2i/edit/alpha, stable-diffusion.cpp prebuilt master-1352, m9ter1a Q6_K denoiser + Qwen3-VL-8B UD-Q4_K_XL encoder + Comfy-Org VAE, `image/qwen-image-2.1-turbo-q6k/{setup,gen}.py`, not served | GREEN 2026-12-28 free T4: 1024² cold 84–91 s/img, peak VRAM ~10.1GB (edit 14,373 MiB, 2048² 363.5s/12,961 MiB); battery 8/8 PASS — 繁體香港茶餐廳 exact, 中英混排 exact, counting/spatial/alpha/edit correct. **Turbo sigmas load-bearing; Qwen Research Licence NON-COMMERCIAL ONLY** (media pitfall 17). See [image/qwen-image-2.1-turbo-q6k/README.md](image/qwen-image-2.1-turbo-q6k/README.md), [docs/qwen-image-2.1-turbo-deep-test.md](docs/qwen-image-2.1-turbo-deep-test.md) |

## Proven on T4 — decision (live-tested 2026-12-15; Nemotron + Valen 2026-12-20, SenseNova 2026-12-25)

| Recipe | What it does | Result |
|---|---|---|
| aixdecision-4b | aiXcoder aiXdecision-261115 (4B, Apache-2.0) predicate/choice/score decisions with calibrated probabilities, repo PyTorch backend `POST /v1/decisions`, manual VM-side scripts in [decision/aixdecision-4b/](decision/aixdecision-4b/) (not wired into deploy.py — not an OpenAI-chat API) | GREEN 2026-12-15 free T4: predicate+choice 62/62, ECE ~2.4–4.6%, mean latency 0.248s, VRAM 9,081 MiB loaded / 13,551 long-ctx. **Score-type weak** (65% SWE / 37.5% general exact, 92.9% within-1, ~0.5 level conservative — recalibrate per task); **abstention poor** (no-evidence p=0.64–0.79 optimistic). T4 fixes load-bearing: FP16 patch, transformers==5.8.1 pin, flash-linear-attention uninstalled (fla kernel 96KB shared > T4 64KB; torch fallback, needle OK to 18.3k but ~4k/~32k geometries 503 OOM). See [docs/aixdecision-4b-deep-test.md](docs/aixdecision-4b-deep-test.md) |
| nemotron-3.5-decision-8b-q6 | NVIDIA Nemotron 3.5 Decision 8B (8.49B, OpenMDW 1.1) community DMix Q6_K GGUF, llama.cpp `/v1/systemone`, manual scripts in [decision/nemotron-3.5-decision-8b/](decision/nemotron-3.5-decision-8b/) | GREEN 2026-12-20 free T4: noul 44/44, choice 47/47, score 61.3% exact ECE 0.297 overconfident (pitfall 29), p50 0.195s, VRAM 9,581 MiB @8k. aiX90 battery 87.8%. See [docs/nemotron-3.5-decision-deep-test.md](docs/nemotron-3.5-decision-deep-test.md) |
| valen-decision-1.5-4b | Valen-Decision-1.5-4B (4.55B, Apache-2.0) multimodal decision + bbox grounding, native Transformers, manual worker [decision/valen-decision-1.5-4b/](decision/valen-decision-1.5-4b/) | GREEN 2026-12-20 free T4: 392 graded, bbox IoU 0.81–0.85 hit@0.5 29/29, 0.105–0.119 s/q, VRAM 8,945 MiB. FP16-cast backbone/FP32 heads + flash_attn stub (pitfall 30). See [docs/valen-decision-1.5-4b-deep-test.md](docs/valen-decision-1.5-4b-deep-test.md) |
| sensenova-decision-4b | SenseNova-Decision-4B (4.55B, Apache-2.0) multimodal decision (noul/choice/score/bbox/temporal) Q8_0 GGUF + F16 mmproj, vendor C++ infer, manual worker [decision/sensenova-decision-4b/](decision/sensenova-decision-4b/) | GREEN 2026-12-25 free T4: peak VRAM 5,867 MiB, load+first 17.64s, noul 28/28 EN+ZH Brier 0.0001 ECE5 0.0033, choice EN/ZH 10/10 each, bbox mean IoU 0.898 synthetic 7/7, temporal IoU ~0.754, Q4 accuracy identical to Q8. **~83min sm_75 source build per fresh VM, no prebuilt releases; score head apparently 0-4 scale** (pitfall 39). Vendor Decision Index 79.02/75.80 not reproduced. See [decision/sensenova-decision-4b/README.md](decision/sensenova-decision-4b/README.md) |

## OCR workers (batch, not served)

| Worker | Model | Result |
|---|---|---|
| unlimited-ocr | baidu/Unlimited-OCR (3B, MIT) | **PARTIAL — single-page GREEN, multi-page RED on T4** (2026-12-01, cyc236es, 4 VMs). Native transformers `UnlimitedOcrForConditionalGeneration` (5.22.1), bf16 + `torch.autocast` (mandatory — see `ocr/README.md` pitfall 1). Load 32–34 s, 6.5GB VRAM; decode 32–37 tok/s, ~25–35 s/dense A4 page. Full 18-page GI paper chunked: mean clean-CER 0.052, word recall 0.971. One-shot multi-page ceiling is **3 pages** (4/5/18 OOM in prefill, VRAM +2.4GB/page); 16:9 slides OOM in gundam at any DPI (base only); output is layout-grounded `region [box]text`, NOT markdown, and the "convert to markdown" prompt is ignored (prompt-invariant across 4 prompts); tables detected + transcribed but flattened (no markdown syntax); silent mid-page omission on abstract pages (EOS before the Results tail, 2/3 title pages). Worker: `ocr/unlimited_ocr_deploy.py` (file-based job queue, no tunnel). Full evidence: [docs/unlimited-ocr-deep-test.md](docs/unlimited-ocr-deep-test.md). Skill: `ocr/SKILL.md`. |
| granite-docling-v2-2b | ibm-granite/granite-docling-v2-2b (2.68B stored, Apache 2.0) | **GREEN 2026-12-18** (kyu008008) — page image → DocLang (type+bbox+reading order) → Markdown via docling-core, transformers 5.24.1 sdpa greedy `<doclang>`. **FP32/BF16 only: FP16 overflows to "!" garbage on sm_75** (pitfall 20). Peak VRAM 8,988 MiB FP32 (5,498 BF16 emulated), decode 13–21 tok/s; synthetic 8.9–23.9 s/page, real GI paper 39–55 s/page. Table **21/21 cells exact** incl. merged header, zh-en 7/7, two-column order OK, dense small print 4/4, Markdown export 12/12. Weak: LaTeX formula mangling, rare zh char error （鉍→鈹）, rotated pages drop lines. Worker: `ocr/granite-docling-v2-2b/gen.py` (manual VM-side, not wired). Vs unlimited-ocr: Docling = structure/tables/Markdown; Unlimited = raw text recall, flattened tables. See [docs/granite-docling-v2-2b-deep-test.md](docs/granite-docling-v2-2b-deep-test.md) |
| oxr-1.0 | SoMarkAI/OXR-1.0 (1.379B, custom Apache+terms, USD 2M funding/revenue cap) | **GREEN 2026-12-24** — full pipeline served on free T4: vLLM 0.25.1 FP16 (documented BF16 refused on sm_75) + D-FINE layout GPU + `oxr serve`, CUDA graphs, seqs16, util0.82, port 18080, pipeline max_tokens capped 4096. Page1 1.87 s warm, conc8 6.0 s, 60-row table 33.8 s 60/60, VRAM ~14.1/15.4 GB. Local patches (unit 635/635): contained-duplicate dedupe, glyph repair (H2SO4/H2O/CO2, rest \\square), vertical-CJK column fallback, upside-down retry. Subscript digits are model-side lost (⊗); batched-tokens>=8192 OOM-kills engine; ngram speculative is table-only profile. Recipe: `ocr/oxr-1.0/` (serve_v3.py + battery_v2.py + patches/). |

## Training-track probes (2026-11-24/25)

These seven models were probed for **training** (transformers NF4 QLoRA,
one real training step on a free Colab T4), **not** served via
`deploy_llm.py` — they are not deployable recipes and none is marked
`proven_t4` for inference/serving. They live in `models.json` under the
separate top-level `training_probes` key so `deploy.py` (which reads only
`models["models"]`) is untouched. The catalog's `qwen3.5-4b-q4` Ollama
entry above is a different thing — a queued, unproven *serving* recipe —
and is left untouched. Default stays **Qwen3.5-9B**. Full evidence:
[docs/small-model-training-probes-2026-11-25.md](docs/small-model-training-probes-2026-11-25.md).
The probe scripts themselves — shared harness + per-model runners,
including the Sigma 3B/8B diffusion-aware scripts — live in
[training-probes/](training-probes/).

| Model | Training role | Peak VRAM at step | Capability headline | Key recipe note |
|---|---|---|---|---|
| Alpie Seed 9B (`169Pi/Alpie_seed`, 9.41B, Apache 2.0) | First alternate | 7.57 GB (load 7.12, step 3.0 s, loss 0.2303) | Reasoning 8/8, tool-JSON 2/3, needle 4k PASS | Prefer for reasoning/code papers; keep Qwen3.5-9B default until a head-to-head training run exists |
| TwIL-8B (`webAI-Official/TwIL-8B`, 8.79B) | Reasoning specialist | 5.85 GB (load 5.36, step 6.7 s, loss 0.1178) | Reasoning 7/8, Chinese 3/3, needle 4k PASS | webAI Non-Commercial 1.0 (research/education only), never the general default; verbose thinking traces need generous budgets |
| SenseNova Loop-9B (`sensenova/SenseNova-Loop-9B`, 9.66B, Apache 2.0) | Out of rotation — research only | 8.42 GB (load 7.35, step 15.2 s, loss 0.1754) | Reasoning 4/8, tool-JSON 3/3, 1.7 tok/s | Looped-architecture papers only; budget 2–6× a Qwen3.5-class run; pass `use_cache=False` explicitly on all nested configs |
| Qwen3.5-4B (`Qwen/Qwen3.5-4B`, 4.7B, Apache 2.0) | 4B general ablation arm | 3.33–3.58 GB (load 2.91, loss 0.1832) | 18/21, tool-JSON 3/3, reasoning 5/8, needle 8k PASS | DeltaNet LoRA proven (all 248 LoRA B grads nonzero); `pip uninstall -y torchao` or drop `conv1d` from targets |
| LFM3-1.7B (`LiquidAI/LFM3-1.7B`, 1.73B, LFM Open License v1.0) | Size/agent arm | 1.44 GB (load 1.20, step 0.9 s, loss 0.3153) | Reasoning 7/8, needle 8k PASS, 18.0 tok/s | Needs `trust_remote_code`; score tools in native `<tool_call>` format, not raw JSON; 13 depthwise conv kernels stay frozen |
| Dory 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, OpenMDW-1.1) | No rotation place | 3.24 GB (load 2.84, step 2.8 s, loss 0.1286) | Tool-JSON 3/3, reasoning 4/8, needle 8k PASS | Needs transformers git main (≥5.24); shipped 5.22.1 fails at load |
| MiniCPM5-2B (`openbmb/MiniCPM5-2B`, 2.52B, Apache 2.0) | Fallback only | 2.28 GB (load 1.95, step 1.2 s, loss 0.3134) | 15/21 (lowest), tool-JSON 2/3, reasoning 5/8 | Cleanest port (native 5.22.1, standard Llama); fallback only if both Qwen3.5-4B and LFM3 are unavailable |

Cross-cutting findings:
- **Needle 8k via transformers generate OOMs on a T4 for every 8–9B model**
  (SDPA math path on sm_75 materializes the [heads, seq, seq] score tensor)
  — long-context eval for 8–9B needs llama.cpp/vLLM or chunked attention —
  while **all four smaller models passed 8k**.
- **Shipped torchao 0.10.0 breaks any LoRA target list containing a Conv1d**
  — uninstall it (`pip uninstall -y torchao`) or drop the conv target.
  Depthwise conv kernels (groups 2048/8192) cannot take PEFT LoRA at r=16
  in either case; they stay frozen and are a negligible param count.

## The llamacpp backend

`deploy_llm.py` supports `backend: "llamacpp"` (added 2026-10-11 for
qwen3.5-arch models Ollama can't run). Stage 1 installs the pinned
llama.cpp CUDA tarball **plus the separate cudart tarball** and exposes
`bin/llama-server` at a stable path; stage 3 downloads the single GGUF
(`recipe["gguf_file"]` from the HF repo) via huggingface_hub; stage 4
serves `llama-server -m <gguf> --jinja -ngl 99 -fa on -c <ctx> --port <port>`
with `LD_LIBRARY_PATH` pointed at the cudart bundle **plus
`/usr/lib64-nvidia`** (libcuda.so.1 — pitfall 16). Smoke test is the
OpenAI `/v1/chat/completions` probe (same as vllm). Critical pitfall: the
CUDA tarball ships **no** libcudart — without the cudart bundle
libggml-cuda.so fails to load and llama-server silently runs on CPU
(0 MiB VRAM, ~0.5 tok/s); the driver dies loudly if libcudart is missing.

Queued (recipes in catalog, tags verified, not yet live-tested):
qwen3.5-4b-q4, qwen3.5-27b-q4 (≥24GB), qwen2.5-7b-awq (vLLM, T4-tight),
phi4-14b-q4 (≥24GB), gemma4-e4b-q4, gpt-oss-20b (T4-tight, 14GB),
deepseek-coder-6.7b-q4, llama3.1-8b-q4.

## Pitfalls (learned live)

1. **`tunnel_discover` appends `/v1`** to scraped URLs (OpenAI convention).
   Ollama's `/api/*` endpoints need the bare host — `deploy.py` strips a
   trailing `/v1` per backend. If you hand-roll a smoke test, normalize first.
2. **Egress proxy quirk (this VM)**: tunnel POSTs sometimes return HTTP 200
   with a 0-byte body, and the first tunnel POST can hang ~120s on a
   user-confirmation gate. Treat 200-with-unreadable-body as serving-OK
   (warning, not failure); use generous POST timeouts (300s).
3. **Upload limits**: `colab.py upload` has a ~60s timeout and ~10MB cap;
   parent dirs must exist on the VM. Heavy downloads happen on the VM.
4. **`exec_detach` has no failure signal** — the driver writes status at
   every stage; "status file missing after N minutes" is itself the error.
5. **Ollama `hf.co/` refs work**: any quality GGUF on HuggingFace is
   deployable as `hf.co/<user>/<repo>:<quant>` with zero conversion.
6. **VRAM math for sizing**: Q4_K_M ≈ 0.5 bytes/param. 15GB T4 fits up to
   ~20B dense at Q4; text encoders + VAE add ~2–8GB on top of the DiT.
7. **Do not use BF16 + `enable_model_cpu_offload`** for image DiTs on Colab:
   ~15GB of weights parked in the 12GB system-RAM cgroup → kernel OOM-kill
   (learned on FLUX.2 klein). GGUF quants are the way.
8. **Colab 90-min idle timeout, 24h max.** Free sessions get reclaimed
   without warning (observed 30–60 min lifetimes under load). Keep deploys
   idempotent so a rerun converges fast.
9. **Torchao**: Colab ships torchao 0.10; peft needs >0.16 → ImportError at
   `get_peft_model`. The driver uninstalls torchao after pip installs.
10. **transformers pin**: keep `transformers>=4.46,<5.0` on Colab; 5.x breaks
    things (and Colab's preinstalled deps conflict with tight pins — the
    driver avoids over-pinning).
11. **qwen3-vl: use the `-instruct` tag, not the bare size tag.** The bare
    `qwen3-vl:8b` (and `:30b`) tags are thinking builds; Ollama ignores
    `think=false` on them, so every request burns hidden CoT tokens before
    answering (community-measured 8–70s on long inputs). For predictable
    latency always pin `:8b-instruct` / `:30b-a3b-instruct`. (Verified
    2026-10-09: bare :8b digest 901cae732162 vs :8b-instruct 0533d74300e4.)
12. **Multi-image same-size merge (ollama/ollama#17321).** Two same-size
    images in one /api/chat message are silently merged into video frames —
    the model reports seeing only one image. For multi-image prompts, vary
    each image's resolution (or use explicit [img-N] placeholders).
13. **`deploy.py`'s built-in smoke test used to be text-only.** `/api/generate
    "What is 2+2?"` proves the model serves but never exercised vision.
    Vision recipes (`"vision": true`) now get an extra VM-side `/api/chat`
    images[] describe-test during deploy — a green deploy of a vision recipe
    implies the describe-test passed, not just the text probe.
14. **Recipe `ctx` is now wired through to Ollama (2026-10-15).** Ollama
    serves at `num_ctx=4096` by default; the driver used to ignore the
    catalog's `ctx` for the ollama backend, so every recipe claiming 8192+
    was silently truncated at serve time (caught on the CLM run, whose
    harness peaks ~8k tokens). The driver now builds a
    `<catalog-key>-ctx<N>` Modelfile variant after pull and records it as
    `served_model` in `/content/deploy_status.json`; `deploy.py` probes the
    variant in the smoke test. >8k claims are capped to 8192 on <30GB GPUs
    (KV-cache OOM guard); `clef-flash` 262144 / `qwen3-vl` 32768 need ≥24GB
    to serve their full claims.
16. **llama.cpp silent CPU fallback via missing libcuda (2026-12-08).**
    Even with the cudart bundle on `LD_LIBRARY_PATH`, `libggml-cuda.so`
    also needs `libcuda.so.1`, which lives in `/usr/lib64-nvidia` on Colab
    images and is not on the default loader path. Without it llama-server
    starts healthy but runs on CPU: 0 MiB VRAM, ~1.6 tok/s (OCC-4B test,
    cuda-13.0 image). Fix: `LD_LIBRARY_PATH=/content/cudart:/usr/lib64-nvidia:...`
    (patched into `deploy_llm.py` 2026-12-08). Manual serves must add it
    too, and any serve script should hard-fail if VRAM < 1 GB after health.
    Related: port 8080 is occupied on the Colab VM — manual llama-server
    serves used 18080; `pkill -f llama-server` may not kill it, kill by PID.
17. **aiXdecision-4B T4 stack (2026-12-15).** Stock route fails three
    ways on T4: BF16 dtype (sm_75), transformers 5.24.1 (repo version
    check rejects it — pin 5.8.1), and flash-linear-attention (fla
    GatedDeltaNet chunk kernel needs 96KB shared memory > T4 64KB —
    uninstall fla, torch fallback). `decision/aixdecision-4b/setup.py`
    does all three idempotently. Fallback long context is
    geometry-fragile: needle fine to 18.3k tokens, but ~4k/~32k
    lengths OOM (HTTP 503) while 8k/16k succeed — do not promise a
    clean context cap. Score-type levels run ~0.5 conservative and
    no-evidence abstention is optimistic (p 0.64–0.79); threshold
    gates accordingly.
18. **Ollama is not on PATH in `colab.py console` shells.** The binary lives
    at `/content/ollama-dist/bin/ollama` (`which ollama` returns nothing) —
    use the full path or `export PATH=/content/ollama-dist/bin:$PATH` in
    hand-rolled console commands (driver itself always uses the full path).
19. **MiniCPM5 needs llama.cpp ≥ b12847 + thinking ON (2026-12-18).**
    The model-card minimum build is b12847 (repo pin bumped from
    b12669; pin build-tag release assets — "latest" may carry none).
    Tool calling collapses with thinking off (6/12, zero-call refusals)
    vs 11/12 on; toggle is `chat_template_kwargs.enable_thinking`,
    traces land in `reasoning_content`. Forced `tool_choice` is
    ignored in both modes (same as Nanbeige/OCC-4B).

20. **Granite Docling V2 FP16 overflow (2026-12-18).** On T4/sm_75,
    FP16 generates "!" repeated to max_new_tokens (invalid DocLang,
    267 s wasted). Use FP32 (fastest, 9.0GB peak) or BF16 (emulated,
    5.5GB peak, 12.1 tok/s). Same BF16-trained-model trap class as
    Molmo3; MolmoWeb2/Dust FP16 working does not generalize. Decode
    with `skip_special_tokens=False` or DocLang tags vanish.

21. **Chronos-3 cross_learning leakage (2026-12-18).** `predict_df`
    defaults `cross_learning=True`: batched ids attend to each other, so
    overlapping walk-forward windows leak future data into earlier
    origins (fake NVDA direction 0.894 vs honest 0.574). Always pass
    `cross_learning=False` for independent series/backtests.

22. **Hy-MT3 llama.cpp silent CPU fallback (2026-12-18).** Prebuilt
    b12847 CUDA asset needs cudart libs symlinked next to llama-server
    AND `/usr/lib64-nvidia` in LD_LIBRARY_PATH; missing either = CPU at
    4 tok/s, VRAM 0, no error. Do not source-build llama.cpp on the
    2-core VM (>60 min); use the official prebuilt + cudart assets.

23. **WeMM-Video-2B pin + BF16 cast (2026-12-18).** Pin
    `transformers==5.2.0` (5.24.1 generate dies on cache
    `get_query_offset`) and cast the 56 residual BF16 audio-qformer
    params/buffers to FP16 after load, else every audio call dies
    Half-vs-BFloat16. Both fixes are in `vision/wemm-video-2b/gen.py`.

24. **Unlimited-SVG T4 load patches (2026-12-18).** BF16-emulated +
    eager only (FP16 `masked_scatter_` dies, sdpa unsupported),
    transformers==4.46.3. Safetensors header lacks `__metadata__`:
    stream-rewrite adding `format=pt`, then streamed
    `low_cpu_mem_usage+device_map=cuda` load (card load_file branch
    RAM-OOMs). Vendor SAM attention materializes 12 GiB attn_bias at
    2048px: chunked query-row monkeypatch required. All in
    `svg/unlimited-svg/gen.py` — do not remove.

25. **BuzzASR prompt baked in (2026-12-19).** Do not pass
    `language=`/`task=`/`forced_decoder_ids` — the Cantonese prompt is in
    the generation config and plain `generate(feats)` (FP16,
    transformers 5.24.1) is the proven route. Output Traditional, no
    punctuation; silence/near-silence hallucinates a single char, so
    VAD-gate upstream; code-mixed Cantonese/English CER 22.4% is the
    weak spot. `asr/buzzasr-cantonese/gen.py`.
26. **Konan-Embedding-21 prompts + FP16 NaN (2026-12-19).** Queries
    MUST encode `prompt_name="query"` (`query: `), documents
    `prompt_name="document"` (`passage: `), images no prompt —
    no-prompt cross-lingual R@1 collapses 1.000 → 0.111. FP16+SDPA
    NaNs at ≥6k tokens (finite 5k); chunk ≤4-5k tokens, FP32 8k works
    at 13,166 MiB peak, BF16 8k OOMs. 256-d truncation lossless on the
    test corpus. `embedding/konan-embedding-21/gen.py` hard-fails
    >5000-token docs.
27. **SmolSwarm-9B truncation/budget (2026-12-19).** Verbosity, not
    reasoning, is the dominant failure: 55/144 calls hit the cap
    (1024 solo/R1, 384 revision), 49 unparseable, even with 120/60-word
    prompt caps (load-bearing — do not drop). Vendor sampling
    T1.0/top-p1.0/top-k40, `-np 4 -c 65536` q8 KV, 9,819 MiB. Board
    revision round added nothing over R1 majority vote (11/16 both,
    agents 40/64 → 38/64) at 5.58x solo tokens — spend budget on more
    R1 samples / larger caps first. `swarm/smolswarm-9b/board_harness.py`.
28. **GeoGSplat BF16 OOM + JIT + knn stub (2026-12-19).** Vendor BF16
    default OOMs the T4 (SDPA math path, sm_75); use fp32 Predictor +
    `autocast(float16)` patch (3.41 s/scene, 2.70 GiB, PSNR ~fp32) or
    plain fp32 (9.5 s, 3.38 GiB). Do not build PyTorch3D — sole use is
    `knn_points`, replaced by the exact pure-torch stub in
    `3d/geogsplat/pytorch3d_stub/`. gsplat==1.5.3 JIT-compiles sm_75 on
    first render: 692.7 s incl. first render, cached per VM — budget
    ~12 min and expect a redo if the session is reclaimed mid-JIT.

29. **Nemotron Decision score overconfidence (2026-12-20).** Community
    DMix Q6_K GGUF + llama.cpp b13335 prebuilt `/v1/systemone` is the
    T4 route (official BF16 ~17GB / NVFP4 Blackwell-only do not fit);
    `-fa on` works on sm_75 here, `-b`/`-ub` must equal `-c` (one
    prefill pass per read). noul/choice calibrated (ECE 0.004/0.019)
    but score exact 61.3% with ECE 0.297 at mean conf 0.852 — use
    expected score/within-1 (96.8%), recalibrate per task.
    Multi-question shared-state requests: no speedup.
    `decision/nemotron-3.5-decision-8b/`.
30. **Valen-Decision FP16-cast + flash_attn stub (2026-12-20).**
    Modeling code imports flash_attn unconditionally (sm80+); raising
    stub + SDPA never calls it on T4. Cast ONLY BF16 backbone
    params/buffers to FP16 — FP32 decision/grounding heads must stay
    FP32 (whole-model FP16 breaks them); 0.103 vs 0.374 s/q BF16.
    `execution="shared_state"` required for bbox. Pack questions per
    state (58/state, 12.82 q/s); conf<0.7 is the review band;
    small bbox targets IoU 0.696 — crop-zoom re-query.
    `decision/valen-decision-1.5-4b/gen.py`.
31. **Muse Glimmer reasoning-token budget (2026-12-20).** IQ3_M 30B
    lean llama.cpp build (FORCE_CUBLAS, FA/NCCL/graphs off) decodes
    6.42 tok/s at 12,851 MiB ctx8192 text-only. Reasoning tokens
    count against max_tokens: 64-token budgets return EMPTY content
    (looks like needle/determinism failure — it is budget). Budget
    >=512, default 1024. 32k ctx loads but 11k-prompt needle took
    967 s — not a long-context route on T4.
    `llm/muse-glimmer-1.5-30b-iq3/`.

32. **NemoChonk 95B mmap-streaming tiers (2026-12-20).** Uniform
    IQ2_XXS 28.2GB is the free-T4 sweet spot (14.18 tok/s long,
    28/32, stable); IQ1_S fast but loops zh/code, IQ3_XXS fluent
    but disk-bound 2.66 tok/s, DMix-Q2_K crashes deterministically
    12/32 (mixed IQ2/IQ3 experts). `-cmoe -lm mmap --moe-cache-fit`
    mandatory, raw `[INST]` only, LD_LIBRARY_PATH needs
    /usr/lib64-nvidia, MTP draft hurts under disk-streaming, cold
    run 3-5x slower than warm. `llm/nemochonk-95b-iq2/`.

33. **Strata Qwen4-35B-A3B Compact on Colab (2026-12-23).**
    `--model Compact` alone resolves to NemoChonk-Nano-95B Compact
    (38 GB) — `--family qwen4-35b-a3b` is mandatory, verify with
    `--plan`. Port 8080 is Colab's own node app: launch fails rc 6
    AFTER the full download+convert (~17 min) — use `--port 18080`.
    Force `--ple q4` (Q8 PLE table 21.76 GB cannot fit 12 GiB RAM;
    Q4 works via mmap/direct-IO). Compact v3 file is 15.26 GB, not
    the card's 11.49 GB; setup converts `.strata` to GGUF + dense.bin,
    ~32 GB on disk total. Driver 580 picks the cuda13 q4_lite engine
    even on sm_75. Warm launch ~110 s, VRAM 14,137 MiB, decode
    27.8 tok/s short. Thinking off at launch or per-request
    (`enable_thinking`/`reasoning_effort`); `--mtp off` still passes
    spec-3 to the engine (A/B inconclusive). Vision runs on CPU
    (`--vision cpu`, 11-23 s/image). Balanced/Ultra/Loop untested.
    `llm/qwen4-35b-a3b-strata-compact/`.

34. **OXR-1.0 on Colab T4 (2026-12-24).** Documented `--dtype bfloat16`
    is refused by vLLM on sm_75 (needs cc>=8.0) — `--dtype half` matches
    hosted quality. Port 8080 is Colab's own; use 18080. Pipeline default
    `max_tokens: 8192` vs `--max-model-len 8192` 400s every recognition
    call (pipeline code 1137) — cap 4096. CUDA graphs + layout-on-GPU +
    util 0.82 + seqs 16 is the sweet spot; prefix caching/seqs24 no gain,
    `--max-num-batched-tokens >=8192` or util 0.86 CUDA-OOM-kills the
    engine (layout holds 590 MiB). ngram speculative: big table -12..16%,
    normal page +29..44% (table-heavy profile only). Subscript digits
    systematically become ⊗ (no crop/prompt fix); transformers-direct
    load is broken/EOS-blind. `ocr/oxr-1.0/`.

35. **RePixel on Colab T4 (2026-12-24).** Stock Colab has no Vulkan ICD,
    so Burn/wgpu sees no GPU. Craft an ICD JSON pointing at
    `/usr/lib64-nvidia/libEGL_nvidia.so.0` (+ `VK_ICD_FILENAMES`/
    `VK_DRIVER_FILES`/`LD_LIBRARY_PATH=/usr/lib64-nvidia`).
    `libGLX_nvidia.so.0` is rejected by the Vulkan loader
    (`vk_icdGetInstanceProcAddr`) and Burn then silently computes on CPU
    while `models status` still says "graphics card" — verify with
    nvidia-smi VRAM/util, never status text (web-photo 128px: 227s CPU
    fallback vs seconds GPU). General/art are CPU by design; photo/
    web/text/faces/compression GPU. Fine-detail/dust/colorize refused
    on Linux upstream and 12GB RAM is under their 16GB gate; a patched
    HEAD build installs fine-detail (372s) but a 256->1024 tile did not
    finish in 520s on T4. Autotune repeats every CLI process — batch
    many images per call. `image/repixel/`.

36. **BrainToken + Brainmu-MCP on Colab T4 (2026-12-25).**
    `pip install --no-deps <brainmu-mcp> mcp==2.3.0` applies --no-deps
    to both -> `mcp_types` missing; install mcp separately with deps
    (lean route: brainmu-mcp --no-deps, no torchvision/timm needed for
    encode/select/align). FP32 weights + internal autocast, peak
    8.68 GiB — do not cast FP16 manually. MEG/fNIRS need bt.GroupSignal
    groups, not plain arrays. Weights layout `<dir>/human/` shared by
    bt.load and MCP via BRAINMU_WEIGHTS_DIR/BRAINTOKEN_WEIGHTS.
    Downstream summarize() features underperform (56% vs 67% mean/std
    = raw alpha, unseen subjects). `neuro/braintoken-human/`.

37. **Cohere Transcribe 2 on Colab T4 (2026-12-25).** Stock Colab
    transformers 5.24.1 is too old for `cohere_asr_v2` — pip `-U`
    `transformers>=5.27` (proven 5.27.1) before load. FP16 both sizes
    (full 4,167 MiB RTF 0.111; Nano 927 MiB RTF 0.062). `zh` is
    Mandarin, not Cantonese: colloquial Yue CER 31.6/25.7% — route
    Yue to BuzzASR/Koelony. Silence/noise give empty hyp (no VAD
    gate needed). `asr/cohere-transcribe-2/`.

38. **WeMM-Embedding-Omni-3B on Colab T4 (2026-12-25).**
    `transformers==5.11.0` exact + `trust_remote_code=True`; vendor
    `torchcodec==0.10.0` pin is ABI-broken on torch 2.14.1 — install
    latest torchcodec. Audio is BF16-only: FP16 load crashes in the
    whisper Q-Former (expected Half, found BFloat16), so audio legs
    pay BF16-on-sm_75 speed (~1.5 s/clip, 7.06 GB); text/image/video
    FP16 is fine (6.67 GB, cosine agreement >=0.9985). Sequential
    embedding only; batched text errors. `embedding/wemm-embedding-omni-3b/`.

39. **SenseNova-Decision-4B on Colab T4 (2026-12-25).** No prebuilt
    vendor releases: building `sensenova-decision-infer` for sm_75
    took ~83 min on free CPU (3600 s cap at 169/322 objects,
    incremental resume +1,406 s) — budget it at session start or
    cache/ship the binary (`/content/sn-cache/`). Poll phase JSON
    only; raw clone/build logs stay in VM files (surfacing them
    tripped an execution-risk flag). Q8 peak VRAM 5,867 MiB, Q4
    accuracy identical (noul p MAE 0.0041). Score head spans
    0.11-3.87 on a 1-5 rubric = apparently 0-4 scale, recalibrate.
    `decision/sensenova-decision-4b/`.


40. **Cascade-3 G3 thinking loops + fit (2026-12-26).** Community G3
    GGUF (14.62 GB) + llama.cpp b13598 fits ctx32768 fully on T4
    (VRAM 14,305 MiB, hybrid KV small, no --n-cpu-moe), decode
    53 tok/s. Thinking ON by default (reasoning_content); at temp 0
    it loops on simple/format/繁中廣東話 prompts — 6/68 battery items
    empty at 1,536 tok, all fixed by enable_thinking=false, 5/6 by
    4,096 budget. Thinking OFF breaks agent step discipline (skips
    steps; ON 9/9, and a `finish` tool in the list invites a
    premature merged call). First request ~80 s warmup.
    `llm/nemotron-cascade-3-30b-a3b-g3/`.

41. **Neutrino-2 fermion runtime on T4 (2026-12-28).** 26.4B in
    4.80 GB, GREEN on SM75 with **fermion-research==0.3.43** —
    0.3.8-era docs claimed Ampere+/SM80+ only, pin the proven
    version. Cold serve ~90 s incl. weights+draft download
    (SHA-verified), VRAM 12.5 GB @32k BF16 KV, auto 4-bit
    Fermion-KV @65k/131k, needle exact @100k prompt tok, decode
    59.7 tok/s (draft head 1.77x vs --no-spec; `spec_active`
    stats field lies). **Restart race**: pkill does not free VRAM
    instantly — wait for <1.5 GB used or the new serve dies
    "Not enough free GPU memory". Effort none garbles arithmetic,
    use low+; CJK semantics may need high. Unknown model name
    ignored (200). Licence Fermion Community 1.1, US$1M cap.
    `llm/neutrino-2/`.

42. **Agent-Venus-35BA3B IQ2_M PLE-lazy fit (2026-12-28).** 25.51GB
    GGUF runs on 15,360 MiB T4 only with `--load-mode mmap
    --lazy-mode on -ot per_layer_token_embd=CPU` (11.52GB PLE table
    stays on disk; RAM used 2.4-3.4GB, page cache absorbs rows) +
    `-ngl 99 -fa on -ctk/-ctv q8_0 --jinja --cache-ram 1024`, port
    18080. VRAM 14,295 MiB @32k, decode 41.6 tok/s (53.0 with
    `--spec-type draft-mtp` n-max 2). **First prompt 158s** cold
    lazy page-in — warm-up request mandatory. IQ3_XXS body ~15.4GB
    cannot fit with mmproj+KV; IQ2_M is the T4 ceiling. Thinking
    OFF drops parallel tool calls / math steps — thinking ON for
    parallel tools + multi-step math. GUI grounding may return
    bbox instead of point — parse both. Apache-2.0.
    `llm/agent-venus-35ba3b-iq2m/`.

45. **Halos-Safety-Reasoner Q8 fit + label drift (2026-12-28).**
    Official FP32 37.6GB/BF16 18.8GB + flash-attn (no sm_75) cannot
    run on T4; bartowski Q8_0 GGUF + mmproj-f16 on llama.cpp b13598
    fits VRAM 10,507 MiB @ctx49152 (19-pair rollout prompt ~30.5k
    tok). **Pass 2 rewrites pass-1 verdicts** (cyclist not_observed
    -> uncertain) despite keep-fixed instruction — lock pass-1
    labels downstream (gen.py does). Screening cues pull borderline
    verdicts (forced-true cue flipped cyclist to uncertain).
    Q4_K_M degrades cyclist to uncertain — Q8 only. First prompt
    ~69s warm-up. `llm/halos-safety-reasoner-q8/`.

46. **Qwen4 KLX2-IQ2_XXS stock route + no MTP (2026-12-28).**
    KarLexAI KLX2-IQ2_XXS (22.91GB, GPU weights ~11.09GB) with PLE
    lazy flags runs official Qwen4-35B-A3B at VRAM 12,367 MiB @16k,
    decode 44.5 tok/s, battery 49/51 — beats Strata Compact every
    axis. **File has no MTP layers**: `--spec-type draft-mtp`
    hard-fails load rc=1 (Venus IQ2_M has MTP, 53.0 tok/s). Cold
    load 183s + first prompt 154s PLE page-in — warm-up mandatory.
    pi-adapted LoRA loads, buys nothing. Apache-2.0.
    `llm/qwen4-35b-a3b-klx2-iq2xxs/`.

47. **Uni-Merge-Qwen3.5-9B Q8_0 thinking split (2026-12-28).**
    10-in-1 merge at ctx32768: VRAM peak 10,251 MiB, decode 25.3
    tok/s, battery 53/57. Thinking-OFF arithmetic is the weak spot
    (347x29, 7^100 mod 13, multiturn all wrong); thinking ON fixes
    all three. Specialist categories (coding/tools/vision/zh) near
    perfect either way. Unused nextn MTP tensors ignored by b13598.
    Licence Apache-2.0 subject to upstream; two components carry
    no explicit licence tag. `llm/uni-merge-qwen3.5-9b-q8/`.

48. **Qwen3.8-27B dense MTP cliff at 64k (2026-12-28).**
    UD-IQ3_XXS + MTP drafter: MTP costs +1.23-1.29 GiB VRAM and
    lifts decode 8.7 -> 11.7-16.4 tok/s on real text/code (20.6
    counting, acceptance 0.42-0.99 by workload). on32k peak
    13,973 MiB is the recommended rung; **on64k loads healthy at
    14,899 MiB then CUDA-OOMs on first request** (248 MiB graph
    buffer) and crashes the server. No CPU eviction any rung.
    `llm/qwen3.8-27b-ud-iq3xxs/`.

49. **tstt local CPU ASR (2026-12-28).** spelabs-ai/tstt v0.5.0
    C99 int8 engine runs Accurate (114M TDT) at RTF 0.0146 and
    Cohere Nano at 0.055 on a quota-bound VM CPU — no GPU needed
    for English/batch ASR. Two traps: Cohere with forced
    `--lang en` (also `tstt serve` default) hallucinates fluent
    text on digital silence (`--lang auto` returns empty) —
    VAD-gate silence upstream; and the release Accurate file
    ships without stored row sums, so load is ~45 ms until
    `tools/add_rowsums.py` (gen.py does it; 1.8 ms after).
    Threads can hurt under CPU quota — measure -t on the target
    box. Cantonese unsupported. Upstream issue #21.
    `asr/tstt/`, workflow transfers in
    `docs/tstt-workflow-optimization.md`.

50. **Qwable-9B Fable-5 distill thinking/warm-up (2026-12-28).**
    empero-ai Q8_0 GGUF + mmproj-f16 runs GREEN on free T4
    (10,235 MiB @32k, 22.6 tok/s short) and ties Uni-Merge-9B
    53/57 on the same battery, with lean agentic finishing
    (9/9 exec-graded, 167.6 tok/solved). Two traps: thinking
    defaults OFF on the llama.cpp route (`--reasoning off`, no
    think block) contrary to the card — thinking ON fixes all
    arithmetic but is 3-4x more verbose than Uni-Merge; and
    cold load is 135s + 72s first-prompt page-in, so warm up
    before timing/TTFT. Licence Apache-2.0 with teacher-trace
    (Claude Fable-5/GPT-5.5) terms caveat.
    `llm/qwable-9b-claude-fable-5-q8/`.

## Media pitfalls (image/video/audio, learned live 2026-10-04/05)

1. **ComfyUI must be >= 0.38** for the `flux2` CLIPLoader type (FLUX.2
   klein); older tags 400 the workflow.
2. **`hf` CLI preserves repo subpaths** on download
   (`unet/distilled-1.1/x.gguf` lands nested) — flatten to the model dir
   before the workflow runs (done in `video/ltx23/setup.py`).
3. **`LTXVAudioVAELoader` scans `models/checkpoints/`**, not `models/vae/`
   — copy the audio VAE there during setup.
4. **Never BF16 + full CPU offload for DiTs on Colab**: ~15GB of weights
   parked in the 12GB system-RAM cgroup → kernel OOM-kill. GGUF quants
   are the way for everything here.
5. **Q3 GGUF text encoder is mandatory for LTX-2.3** — the fp8 encoder
   OOMs. Same class of lesson as (4): size the encoder, not just the DiT.
6. **ComfyUI-GGUF node**: `UnetLoaderGGUF` + per-model CLIP loaders
   (`CLIPLoader` type `flux2`, `QuadrupleCLIPLoader`,
   `DualCLIPLoaderGGUF` type `ltxv`) — the loader must match the model.
7. Long generations: use `exec_detach` + status-file polling (status
   files are written at every stage); a 5-clip chain takes ~38 min —
   well inside session lifetimes, but don't run it in a foreground
   `exec` with a short timeout.
8. **Music lyrics must reach the VM as a file.** `deploy_media.py` writes
   them into `/content/gen_config.json` — never paste multi-line lyrics
   through `exec --code` (shell quoting breaks). Both music `gen.py`
   scripts reproduce the tested lighthouse song from built-in defaults
   when no `--lyrics` is given.
9. **MiniMax Music 3 INT8 repack**: 22GB → 11.9GB (DiT 2.5GB + pruned
   INT8 text encoder 9.2GB + DAV VAE). Probe `SaveAudioAdvanced` and
   fall back to core `SaveAudio` on older ComfyUI builds.
10. **YuE2 on T4**: ~7.25GB weights, no quantization needed; T4 has no
    BF16 so the acoustic stage runs slower than on A100-class GPUs. The
    pack reads weights in the `original` layout (`models/YuE2/YuE2-3B/`,
    `models/YuE2/YuE2-Vae`) — download with `--local-dir` directly there.
11. **Chatterbox env fix**: pip can pull torchvision newer than Colab's
    torch 2.6.0 (`torchvision::nms` missing → LlamaModel import fails) —
    pin `torchvision==0.21.0` and `pip uninstall -y torchao` after
    installing `chatterbox-tts` (done in `audio/chatterbox/setup.py`).
12. **T4 (sm_75) has NO fast attention kernel** — torch 2.11+cu130's
    flash/mem-efficient SDPA both fail with "No available kernel", so
    SDPA silently falls back to the math path and materializes full
    [B, heads, seq, seq] score tensors. Wan 2.1 14B OOM'd at sampling
    step 0 (15.26GB requested at 848x480x33, 9.23GB at 25 frames — both
    over the 15GB card). Workaround: chunked attention
    (`attention_mode="comfy"` on WanVideoModelLoader → ComfyUI
    `optimized_attention`, O(chunk×seq) memory). Developed 2026-10-07
    for Wan 2.1, **not yet live-tested** — do not treat as proven until
    a run completes.
13. **`colab.py exec_detach -f` takes a LOCAL path** (hermes-colab-cli
    v3.3): the wrapper resolves it on the host and dies with
    `exec-detach-no-file` if it does not exist locally. Passing a
    remote path such as `-f /content/setup.py` always dies — pass the
    local script path instead; the wrapper uploads it to
    `/content/<basename>` itself. Bit `deploy_media.py` steps [3/6]/[4/6]
    and the MiniMax H3 test driver on 2026-11-11 (fixed the same day).
    Same class of silent failure: ComfyUI 0.45 `SaveVideo` needs
    `format: "auto", codec: "auto"` — `video/h264-mp4` passes prompt
    validation then writes no file (cost one full 32-min H3 run).

14. **LongCat-AudioDiT2 transformers pin (2026-12-12).** The official
    package needs transformers <5 (4.57.3 proven); Colab's system
    5.24.1 gives NaN in cross-attention (FP16) / constant-RMS noise
    (BF16+autocast), and the official FP32 load OOMs a T4. Route:
    BF16 + `vae.to_half()` + pinned transformers (setup.py does it).
    Also: no text normalization at all — dates/currency/times read as
    gibberish; pre-normalize input text.
15. **Ideogram 4.6 needs ComfyUI master + molbal fork (2026-12-12).**
    The `ideogram4` CLIPLoader type is post-v0.47 core and the GGUF
    arch needs molbal/ComfyUI-GGUF's `UnetLoaderGGUFDynamicVRAM`;
    city96 ComfyUI-GGUF / pinned old ComfyUI will not load it. Peak
    RAM 11.25GB is near the 12GB cgroup — don't add parallel work.
    CJK text elements render as hex gibberish; use FLUX 3 Klein for
    Chinese signage.

16. **ACE Music v1 Flash BF16 hardcode (2026-12-13).** Upstream
    `acemusic/backend/pytorch/lm.py` hardcodes vLLM `dtype="bfloat16"`;
    T4 is cc7.5 and vLLM raises "Bfloat16 only supported cc>=8.0" —
    stock code never starts. Patch to float16 (setup.py does it
    idempotently; re-check after any upstream update). Also: outputs
    are float WAV with peaks >1.0 (max 1.484) — peak-normalize before
    int16/mp3 conversion, and budget RTF ~1.8 gen-only / ~2.8 wall
    (per-invocation load, first job +compile ~10 min).

17. **Qwen-Image-2.1-Turbo sd.cpp route (2026-12-28).** Prebuilt
    stable-diffusion.cpp master-1352 cuda12 + m9ter1a Q6_K GGUF +
    Qwen3-VL-8B UD-Q4_K_XL encoder + Comfy-Org VAE: 1024² cold
    84–91 s/img, peak ~10.1GB, 繁體/混排 signage exact, real alpha,
    edit peak 14,373 MiB. **Turbo schedule load-bearing** (8 steps,
    CFG 1, exact sigmas; default schedule also coherent on 1 seed
    ablation). Outputs RGBA — flatten opaque items downstream.
    **Qwen Research Licence, non-commercial only.**
    `image/qwen-image-2.1-turbo-q6k/`.

## Supervisor (surviving longer than one session)

Free Colab sessions are reclaimed server-side; nothing here prevents
that. `supervise.py` is the honest mitigation: a 5-min real heartbeat
exec (resets the 90-min idle timer), death detection, and rate-limited
auto-redeploy (3 attempts, 60/120/240s backoff, quota failures count,
account rotation opt-in only, never cyc236de/cyc236hk). It keeps a
tunnel when deploy.py's smoke test 403s but the VM reports running,
and — learned 2026-10-25 — a single heartbeat timeout is treated as
transient (2 consecutive transient failures before redeploy), never
as a crash: an uncaught `TimeoutExpired` once killed the supervisor
while the Colab session was still alive.

```bash
python3 supervise.py --model nemotron-3.5-bolt-e4b-q4 --gpu T4 \
  --check-interval 300 --max-restarts 3
# latest tunnel: current-tunnel.txt ; full state: supervisor-state.json
```

**Restart-proofing (2026-10-25):** `supervise_watchdog.sh` + a 10-minute
cron (`supervisor-watchdog`) restarts the supervisor if its process is
dead, without starting a duplicate and without redeploying — a restarted
supervisor first checks `session_alive()` and picks up the live session.
Tested live: killed the supervisor, watchdog restarted it, next heartbeat
was alive with the tunnel unchanged. The cron only reports on a restart,
a >20-min heartbeat gap, or a watchdog failure; routine checks are silent.

**Mini-benchmark (2026-10-25, `mini_bench.py`):** 28 locally-scored checks
on Bolt E4B (temp 0, think off except reasoning): tool 6/6, hierarchy 4/5,
constraints 6/6, multi-turn 3/3, grounding 2/2, reasoning 6/6 — **27/28**.
The one fail: system told it to end every reply with END, user said don't,
it answered "4" with no END. Think-on 9×8 = 72 correct; think-off 9×8 =
"Ninety-two" — do not trust think-off arithmetic on this model. This is a
mini-suite inspired by NVIDIA's axes (BFCL, IHEval, IFBench, MultiChallenge,
RULER), not their official harness.

**Soup + Gemma 4 on T4 (2026-10-25, NEGATIVE for Soup as-is):** Bolt itself
cannot be Soup-trained — NVIDIA's repo is GGUF-only (no safetensors, no
config). Its parent `google/gemma-4-E4B-it` (ungated safetensors, 15.99GB,
model_type `gemma4`) hits four stacked blockers in Soup 0.72.4:
(1) transformers 4.57.6 GemmaFast crashes on the tokenizer's
`extra_special_tokens: ['<|video|>']` list (expects a dict) — workaround:
patch a local copy's tokenizer_config to drop that key;
(2) transformers 4.57.6 does not recognise `gemma4` at all — workaround:
transformers from source (5.21.0.dev0) recognises `Gemma4Config`;
(3) layer streaming explicitly rejects gemma4 (supported up to
gemma3_text);
(4) non-streaming NF4 QLoRA loads 100% of weights but OOMs at the first
training step, even with the full GPU free, and even at the minimum
(batch 1, seq 128, gradient_checkpointing on). So Soup + Gemma 4 needs a
≥24GB GPU, Soup adding gemma4 to streaming, or a different trainer.
Configs + dataset + tokenizer patch for the attempt live in
`soup_gemma4*.yaml`, `soup_data.jsonl`, `patch_tokenizer.py`. Note:
`ollama stop` hung on a second attempt while `pkill -f llama-server`
freed VRAM instantly (Ollama serve stays up, a chat request respawns the
model in ~40s); foreground `colab.py exec` also hung on that step while
`exec_bg` worked — prefer `exec_bg` for stop/train launches.

## Teardown discipline

Always `undeploy` when done: kills server/tunnel procs, then `stop`
halts compute-unit billing immediately. Never leave sessions running —
free-tier quota is per-day and shared across the account.

