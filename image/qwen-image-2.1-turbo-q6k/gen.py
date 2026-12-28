"""Leg4 generation battery via sd-cli. Args: comma item ids or 'all'."""
import json, os, subprocess, time, sys, threading
PH="/content/phase.json"
def st(phase,**kw):
    d={"phase":phase,"t":time.time(),**kw}
    json.dump(d,open(PH,"w"),indent=1); print(d,flush=True)
SIG="1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
sd=json.load(open("/content/sd.json")); SD=sd["sdcli"]; FLAGS=sd["flags"]
os.makedirs("/content/out",exist_ok=True)
# VRAM sampler
peak={"mib":0,"stop":False}
def sampler():
    while not peak["stop"]:
        try:
            v=int(subprocess.check_output("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",shell=True,text=True).strip())
            peak["mib"]=max(peak["mib"],v)
        except Exception: pass
        time.sleep(1)

ITEMS=[
 dict(id="01_tram_en",seed=42,w=1024,h=1024,prompt="a red double-decker tram on a Hong Kong street at dusk, photorealistic"),
 dict(id="02_text_zh",seed=43,w=1024,h=1024,prompt='A Hong Kong cha chaan teng shopfront poster with large clear traditional Chinese characters exactly "香港茶餐廳" as the main sign text, bold black characters on a white signboard, photorealistic street photo'),
 dict(id="03_text_mixed",seed=44,w=1024,h=1024,prompt='A cafe shop sign with exact text "MUSE CAFÉ 繆斯咖啡" in large clear letters on a clean signboard above a cafe entrance, photorealistic'),
 dict(id="04_counting",seed=45,w=1024,h=1024,prompt="exactly five green apples on a white table, top view, photorealistic"),
 dict(id="05_spatial",seed=46,w=1024,h=1024,prompt="a blue cube to the left of a yellow sphere, plain background, studio lighting"),
 dict(id="06_transparent",seed=47,w=1024,h=1024,prompt="a single red apple product shot on a fully transparent background, alpha channel, no background, isolated object"),
 dict(id="07_edit_green_tram",seed=42,w=1024,h=1024,prompt="change the tram color to green, keep everything else the same",ref="/content/out/01_tram_en.png",vision=True),
 dict(id="08_2k",seed=48,w=2048,h=2048,prompt="a red double-decker tram on a Hong Kong street at dusk, photorealistic, highly detailed",vae_tiling=True),
 dict(id="09_ablation_wrong_schedule",seed=42,w=1024,h=1024,prompt="a red double-decker tram on a Hong Kong street at dusk, photorealistic",ablation=True),
]
want=sys.argv[1] if len(sys.argv)>1 else "all"
sel=[it for it in ITEMS if want=="all" or it["id"].split("_")[0] in want.split(",")]
results=[]
if os.path.exists("/content/gen_results.json"):
    results=json.load(open("/content/gen_results.json"))
for it in sel:
    out=f"/content/out/{it['id']}.png"
    cmd=[SD,"--diffusion-model","/content/denoiser.gguf","--vae","/content/vae.safetensors",
         "--llm","/content/llm.gguf","-p",it["prompt"],"-W",str(it["w"]),"-H",str(it["h"]),
         "--steps","8","--cfg-scale","1.0","--sampling-method","euler",
         "-s",str(it["seed"]),"-o",out,"-v"]
    if not it.get("ablation"):
        cmd+=["--sigmas",SIG]
    if FLAGS.get("--diffusion-fa"): cmd+=["--diffusion-fa"]
    elif FLAGS.get("--flash-attn"): cmd+=["--flash-attn"]
    if it.get("vae_tiling") and FLAGS.get("--vae-tiling"): cmd+=["--vae-tiling"]
    if it.get("vision"):
        cmd+=["--llm_vision","/content/mmproj.gguf"]
        # ref flag: prefer -r if present else --ref-image
        if FLAGS.get("--ref-image"): cmd+=["--ref-image",it["ref"]]
        else: cmd+=["-r",it["ref"]]
    st("gen_start",id=it["id"],cmd=" ".join(cmd))
    peak["mib"]=0; peak["stop"]=False
    th=threading.Thread(target=sampler,daemon=True); th.start()
    t0=time.time()
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=1800)
    sec=round(time.time()-t0,1)
    peak["stop"]=True; th.join(timeout=3)
    log=(r.stdout+r.stderr)
    open(f"/content/out/{it['id']}.log","w").write(log)
    rec={**{k:it[k] for k in ("id","seed","w","h","prompt")},
         "ablation":bool(it.get("ablation")),"ref":it.get("ref"),
         "rc":r.returncode,"sec":sec,"peak_vram_mib":peak["mib"],
         "png_bytes":os.path.getsize(out) if os.path.exists(out) else 0,
         "log_tail":log[-1500:]}
    # alpha check
    try:
        from PIL import Image
        im=Image.open(out); rec["png_mode"]=im.mode; rec["png_size"]=list(im.size)
        rec["has_alpha"]=("A" in im.getbands())
        if rec["has_alpha"]:
            a=im.getchannel("A"); rec["alpha_extrema"]=list(a.getextrema())
    except Exception as e:
        rec["png_check_err"]=repr(e)
    results=[x for x in results if x["id"]!=it["id"]]+[rec]
    json.dump(results,open("/content/gen_results.json","w"),indent=1)
    st("gen_done",id=it["id"],rc=r.returncode,sec=sec,peak=peak["mib"],png=rec["png_bytes"])
st("gen_all_done",n=len(sel))
