"""LFM3-Audio-2B generation on Colab T4 (VM-side).

LiquidAI/LFM3-Audio-2B, transformers trust_remote_code, FP16
(AutoModelForMultimodalLM + AutoProcessor, LiquidCodec decode).
GREEN 2026-12-08: load 57.5 s incl. download, peak VRAM 3,990 MiB,
speech-gen RTF ~0.9-1.1 (borderline realtime, no streaming headroom),
all speech out 24 kHz mono WAV. See docs/lfm3-audio-2b-deep-test.md.

Reads /content/gen_config.json:
  {"text1": str (TTS input, required for tts mode),
   "text2": str (optional second TTS utterance -> <out_name>_2.wav),
   "style": str (optional system prompt override, e.g.
             "Perform TTS in Chinese using a female voice."),
   "mode": "tts" (default) | "asr" | "s2s" | "interleaved",
   "audio_path": "/content/input_audio.wav" (asr/s2s input),
   "seed": 42, "out_name": "lfm3_audio_out"}

deploy_media.py wires tts mode only (--text1/--text2/--style); asr/s2s/
interleaved need a hand-written gen_config.json (audio_path uploaded
manually or via --audio-file).
Writes /content/lfm3_gen_status.json.
"""
import json
import os
import sys
import time
import traceback

STATUS = "/content/lfm3_gen_status.json"
CONFIG = "/content/gen_config.json"
MODEL_ID = "LiquidAI/LFM3-Audio-2B"
AUDIO_KW = dict(audio_temperature=1.0, audio_top_k=128,
                audio_repetition_penalty=1.1, audio_repetition_window=4096)


def st(stage, **kw):
    d = {"stage": stage, "time": time.time(), **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


try:
    cfg = json.load(open(CONFIG))
    mode = cfg.get("mode", "tts")
    out_name = cfg.get("out_name", "lfm3_audio_out")
    seed = int(cfg.get("seed", 42))

    import torch
    import soundfile as sf
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    def vram_mib():
        return round(torch.cuda.max_memory_allocated() / 1048576)

    st("load", msg=f"{MODEL_ID} FP16 trust_remote_code")
    t0 = time.time()
    dtype = torch.float16
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID, dtype=dtype, device_map="cuda",
            trust_remote_code=True).eval()
    except Exception as e:
        print("FP16 load failed, retry BF16:", repr(e), flush=True)
        dtype = torch.bfloat16
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID, dtype=dtype, device_map="cuda",
            trust_remote_code=True).eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    codec = processor.audio_tokenizer.to(device="cuda").eval()
    try:
        codec = codec.to(dtype=dtype)
    except Exception as e:
        print("codec dtype cast skipped:", e, flush=True)
    load_s = round(time.time() - t0, 1)
    st("loaded", load_s=load_s, dtype=str(dtype), vram_mib=vram_mib())

    def gen(conversation, max_new_tokens, audio=False, suppress=False):
        torch.manual_seed(seed)
        kw = {}
        if conversation[-1]["role"] == "assistant":
            kw["continue_final_message"] = True
        else:
            kw["add_generation_prompt"] = True
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True,
            return_tensors="pt", **kw).to("cuda")
        gkw = dict(max_new_tokens=max_new_tokens, return_dict_in_generate=True)
        if audio:
            gkw.update(AUDIO_KW)
        if suppress:
            gkw.update(suppress_mixed=True, suppress_audio_out=True)
        t = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, **gkw)
        dt = round(time.time() - t, 2)
        text = processor.decode(
            outputs.sequences[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True)
        wav = None
        if audio and getattr(outputs, "audio_codes", None) is not None \
                and getattr(outputs, "audio_lengths", None) is not None \
                and int(outputs.audio_lengths[0]) > 0:
            with torch.no_grad():
                wav = codec.decode(
                    outputs.audio_codes[:1, :, :outputs.audio_lengths[0]]
                ).audio_values[0].float().cpu().numpy()
        return text, wav, dt

    def save_wav(path, wav):
        sf.write(path, wav, 24000)
        info = sf.info(path)
        return round(info.frames / info.samplerate, 2)

    def tts(system, text, path, max_new_tokens=1024):
        conv = [{"role": "system", "content": system},
                {"role": "user", "content": text},
                {"role": "assistant", "content": "<|audio_start|>"}]
        _, wav, dt = gen(conv, max_new_tokens, audio=True)
        if wav is None:
            raise RuntimeError("no audio codes returned")
        dur = save_wav(path, wav)
        return {"file": path, "duration_s": dur, "gen_s": dt,
                "rtf": round(dt / dur, 3) if dur else None}

    result = {"load_s": load_s, "mode": mode}
    default_system = cfg.get(
        "style", "Perform TTS in American English using a female voice.")

    if mode == "tts":
        if not cfg.get("text1"):
            raise RuntimeError("gen_config.json missing 'text1' for tts mode")
        st("generating", what="tts1")
        r1 = tts(default_system, cfg["text1"], f"/content/{out_name}.wav")
        result.update(wav1=r1["file"], dur1_s=r1["duration_s"],
                      gen1_s=r1["gen_s"], rtf1=r1["rtf"])
        if cfg.get("text2"):
            st("generating", what="tts2")
            r2 = tts(default_system, cfg["text2"],
                     f"/content/{out_name}_2.wav")
            result.update(wav2=r2["file"], dur2_s=r2["duration_s"],
                          gen2_s=r2["gen_s"], rtf2=r2["rtf"])
    elif mode == "asr":
        if not cfg.get("audio_path"):
            raise RuntimeError("gen_config.json missing 'audio_path' for asr")
        lang = cfg.get("language", "English")
        conv = [{"role": "system", "content": f"Perform ASR in {lang}."},
                {"role": "user", "content": [
                    {"type": "audio", "audio": cfg["audio_path"]}]}]
        st("generating", what="asr")
        text, _, dt = gen(conv, 512, suppress=True)
        txt_path = f"/content/{out_name}.txt"
        open(txt_path, "w").write(text.strip())
        result.update(txt=txt_path, transcript=text.strip(), gen_s=dt)
    elif mode in ("s2s", "interleaved"):
        if mode == "s2s":
            if not cfg.get("audio_path"):
                raise RuntimeError(
                    "gen_config.json missing 'audio_path' for s2s")
            user = {"role": "user", "content": [
                {"type": "audio", "audio": cfg["audio_path"]}]}
        else:
            if not cfg.get("text1"):
                raise RuntimeError(
                    "gen_config.json missing 'text1' for interleaved")
            user = {"role": "user", "content": cfg["text1"]}
        conv = [{"role": "system",
                 "content": "Respond with interleaved text and audio."},
                user,
                {"role": "assistant", "content": "<|mixed_start|>"}]
        st("generating", what=mode)
        text, wav, dt = gen(conv, 1024, audio=True)
        if wav is None:
            raise RuntimeError("no audio codes returned")
        path = f"/content/{out_name}.wav"
        dur = save_wav(path, wav)
        result.update(wav1=path, answer_text=text, duration_s=dur,
                      gen_s=dt, rtf=round(dt / dur, 3) if dur else None)
    else:
        raise RuntimeError(f"unknown mode {mode!r}")

    result["vram_peak_mib"] = vram_mib()
    st("done", ready=True, **result)
except Exception as e:
    st("fatal", ready=False, error=f"{type(e).__name__}: {e}",
       tail=traceback.format_exc()[-2000:])
    sys.exit(1)
