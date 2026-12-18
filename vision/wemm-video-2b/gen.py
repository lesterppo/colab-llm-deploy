#!/usr/bin/env python3
"""WeMM-Video-2B video+audio understanding worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-18. Reads /content/wemm_config.json:
{"jobs":[{"media":{"type":"video","video":"/content/clip.mp4","fps":2.0,
"min_frames":4,"max_frames":16,"total_pixels":262144},"prompt":"..."}]}
Media type video|audio|image (video carries its audio track).
Writes /content/wemm_out.json.

MANDATORY (pitfall 23): transformers==5.2.0 pin (5.24.1 generate dies on
cache get_query_offset) AND cast 56 residual BF16 audio-qformer
params/buffers to FP16 after load (else audio dies Half-vs-BFloat16).
"""
import json, subprocess, sys
subprocess.run([sys.executable,"-m","pip","install","-q","av","transformers==5.2.0"],check=True)
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
MID="tencent/WeMM-Video-2B"
processor=AutoProcessor.from_pretrained(MID,trust_remote_code=True)
model=AutoModelForImageTextToText.from_pretrained(
    MID,trust_remote_code=True,dtype=torch.float16,
    attn_implementation="sdpa",device_map="cuda").eval()
ncast=0
for p in model.parameters():
    if p.dtype==torch.bfloat16: p.data=p.data.to(torch.float16); ncast+=1
for b in model.buffers():
    if b.dtype==torch.bfloat16: b.data=b.data.to(torch.float16)
print("cast bf16->fp16 params:",ncast)  # expect 56
cfg=json.load(open("/content/wemm_config.json")); out=[]
for job in cfg["jobs"]:
    content=[job["media"],{"type":"text","text":job["prompt"]}]
    inputs=processor.apply_chat_template(
        [{"role":"user","content":content}],add_generation_prompt=True,
        tokenize=True,return_dict=True,return_tensors="pt",
        enable_thinking=False).to("cuda")
    with torch.inference_mode():
        ids=model.generate(**inputs,max_new_tokens=job.get("max_new_tokens",256),
                           do_sample=False)
    txt=processor.tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:],
                                   skip_special_tokens=True).strip()
    out.append({**job,"answer":txt}); print(txt)
json.dump(out,open("/content/wemm_out.json","w"),ensure_ascii=False,indent=1)
print("peak MiB",round(torch.cuda.max_memory_allocated()/1048576))
