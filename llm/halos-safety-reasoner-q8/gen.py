"""Two-pass Halos rollout review against the served Q8 model.
Usage: python3 gen.py [scene_dir]   (default /content/example/cyclist-merge)
Scene dir needs context.json + Fxx.jpg/Gxx.png per context image_order.
Pass 1 verdicts are LOCKED into the final report (pass 2 drifts -
proven 2026-12-28: cyclist not_observed -> uncertain in pass 2).
Writes /content/halos_report.json, prints verdicts + validation."""
import base64, io, json, re, sys, time, urllib.request
from PIL import Image, ImageOps

SCENE = sys.argv[1] if len(sys.argv) > 1 else "/content/example/cyclist-merge"
BASE = "http://127.0.0.1:18080"
SYSTEM = open("/content/example/prompts/system_prompt.txt").read()
RUBRIC = open("/content/example/prompts/prompt.txt").read()
SCHEMA = json.load(open("/content/example/prompts/response_schema.json"))
ctx = json.load(open(f"{SCENE}/context.json"))

def part(fid):
    cam = fid.startswith("F")
    im = Image.open(f"{SCENE}/{fid}{'.jpg' if cam else '.png'}").convert("RGB")
    if cam: im = ImageOps.pad(im, (576, 320), method=Image.Resampling.LANCZOS, color=(20, 20, 20))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=90)
    return {"type": "image_url", "image_url":
            {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}

IMAGES = [part(fid) for fid in ctx["image_order"]]

def chat(text, max_tokens):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": IMAGES + [{"type": "text", "text": text}]}]
    body = {"model": "halos", "messages": msgs, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r: ans = json.load(r)
    return ans["choices"][0]["message"].get("content") or "", round(time.time() - t0, 1), ans.get("usage")

def parse(text):
    t = text.strip()
    if t.startswith("```"): t = re.sub(r"^```(?:json)?\n?|\n?```$", "", t)
    return json.loads(t)

# Pass 1: classification only
req1 = (RUBRIC + "\nCURRENT PASS: CLASSIFICATION ONLY\n"
        "Apply the evidence and label definitions above, but defer all explanations, "
        "citations, measurements and other annotation fields to a later pass. "
        "For this pass return ONLY one JSON object with exactly two keys: "
        '"at_fault_collision" and "offroad". Each value must be "confirmed", '
        '"uncertain", or "not_observed". Do not include reasoning or markdown.\n'
        "\nSCENE INPUT\n" + json.dumps(ctx, ensure_ascii=False))
decision_text, w1, u1 = chat(req1, 64)
decisions = parse(decision_text)
assert set(decisions) == {"at_fault_collision", "offroad"}, decisions
print(f"pass1 {decisions} {w1}s prompt_tok={(u1 or {}).get('prompt_tokens')}", flush=True)

# Pass 2: explanation, occurrences locked afterwards
req2 = (RUBRIC + "\nReturn JSON matching this schema:\n" + json.dumps(SCHEMA) +
        "\nCURRENT PASS: EXPLANATION\nYour first-pass event decisions are quoted below. They are model "
        "predictions, not ground truth. Produce the full requested annotation from the same evidence, "
        "keeping these event occurrences fixed. Explain supporting evidence and uncertainty; do not "
        "invent evidence to justify a decision. If evidence conflicts with a decision, state that "
        "conflict explicitly.\nFIRST-PASS MODEL RESPONSE (JSON-encoded text): " +
        json.dumps(decision_text, ensure_ascii=False) +
        "\nSCENE INPUT\n" + json.dumps(ctx, ensure_ascii=False))
report_text, w2, u2 = chat(req2, 2560)
report = parse(report_text)
drift = {}
for e in report.get("events", []):
    if e.get("occurrence") != decisions.get(e.get("event_type")):
        drift[e["event_type"]] = {"pass2_said": e.get("occurrence"), "locked": decisions[e["event_type"]]}
    e["occurrence"] = decisions[e["event_type"]]
try:
    import jsonschema
    jsonschema.Draft202012Validator(SCHEMA).validate(report); schema_ok = True
except Exception as e:
    schema_ok = False; print("schema invalid:", str(e)[:300])
out = {"case_id": ctx["case_id"], "decisions_pass1": decisions, "pass2_drift": drift,
       "schema_valid": schema_ok, "pass1_wall_s": w1, "pass2_wall_s": w2, "report": report}
json.dump(out, open("/content/halos_report.json", "w"), indent=1, ensure_ascii=False)
print(f"pass2 {w2}s schema_valid={schema_ok} drift={drift}")
print(report.get("summary", "")[:800])
