#!/usr/bin/env python3
"""BrainAgent: DeepSeek-flash planner + deployed BrainToken tools (Colab tunnel).
Usage: brain_agent.py <tunnel_url> <token_file>
"""
import json, sys, urllib.request
sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_json_response

TUNNEL = sys.argv[1].rstrip("/")
TOKEN = open(sys.argv[2]).read().strip()
TRANSCRIPT = []

import os, subprocess, base64
def call_tool(name, args):
    payload = base64.b64encode(json.dumps({"name": name, "args": args}).encode()).decode()
    code = ("import urllib.request,json,base64;"
            f"body=base64.b64decode('{payload}');"
            "tok=open('/content/brain_token.txt').read().strip();"
            "req=urllib.request.Request('http://127.0.0.1:8765/tool',data=body,"
            "headers={'Content-Type':'application/json','Authorization':'Bearer '+tok});"
            "print('RESULT_JSON:'+urllib.request.urlopen(req,timeout=280).read().decode())")
    env = dict(os.environ, PYTHONPATH=os.path.expanduser("~/.local/lib/python3.12/site-packages"))
    out = subprocess.run(["python3", os.path.expanduser("~/workspace/hermes-colab-cli/colab.py"), "console",
                          "-s", "brainagent1", "--registry-file",
                          "/home/hatch/workspace/braintoken-colab-20261225/registry3.json",
                          "--timeout", "300", "--cmd", f'python3 -c "{code}"'],
                         capture_output=True, text=True, timeout=360, env=env)
    line = [l for l in out.stdout.splitlines() if "RESULT_JSON:" in l]
    if not line:
        raise RuntimeError(f"tool transport failed: {out.stdout[-500:]} {out.stderr[-500:]}")
    res = json.loads(line[-1].split("RESULT_JSON:",1)[1])
    TRANSCRIPT.append({"tool": name, "args": args, "result": res})
    print(f"  tool {name} {args} -> {json.dumps(res)[:300]}", flush=True)
    return res

TOOLS = [
 {"type":"function","function":{"name":"list_cases","description":"List blinded neural cases with questions and choices","parameters":{"type":"object","properties":{}}}},
 {"type":"function","function":{"name":"token_stats","description":"BrainToken codebook entropy/usage/repeat stats for a case","parameters":{"type":"object","properties":{"case_id":{"type":"string"}},"required":["case_id"]}}},
 {"type":"function","function":{"name":"reference_profiles","description":"Reference token stats per known source (human/monkey/mouse modalities) for species identification","parameters":{"type":"object","properties":{}}}},
 {"type":"function","function":{"name":"qc_recon","description":"Encode-decode reconstruction quality, RMS, dead channels for an EEG case","parameters":{"type":"object","properties":{"case_id":{"type":"string"}},"required":["case_id"]}}},
 {"type":"function","function":{"name":"classify_eyes","description":"Trained MLP head p(eyes closed) + alpha ratio for resting EEG case","parameters":{"type":"object","properties":{"case_id":{"type":"string"}},"required":["case_id"]}}},
 {"type":"function","function":{"name":"channel_bandpower","description":"Band power of one channel in a time window (seconds)","parameters":{"type":"object","properties":{"case_id":{"type":"string"},"channel":{"type":"string"},"t0":{"type":"number"},"t1":{"type":"number"},"lo":{"type":"number"},"hi":{"type":"number"}},"required":["case_id","channel","t0","t1"]}}},
 {"type":"function","function":{"name":"segment_stats","description":"RMS/mean per quarter of window, for artifact/anomaly detection","parameters":{"type":"object","properties":{"case_id":{"type":"string"}},"required":["case_id"]}}},
 {"type":"function","function":{"name":"submit_answer","description":"Submit final answer for a case (exact choice string)","parameters":{"type":"object","properties":{"case_id":{"type":"string"},"answer":{"type":"string"}},"required":["case_id","answer"]}}},
]

def chat(messages):
    body = json.dumps({"model": "deepseek-flash", "messages": messages, "tools": TOOLS,
                       "tool_choice": "auto", "temperature": 0.2}).encode()
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    add_surrogate_to_request(req, "custom.deepseek", allowed_hosts=["api.deepseek.com"])
    return read_json_response(urllib.request.urlopen(req, timeout=300))

cases = call_tool("list_cases", {})["cases"]
print(f"{len(cases)} cases", flush=True)
for case in cases:
    print(f"\n=== {case['case_id']}: {case['question']} choices={case['choices']}", flush=True)
    messages = [
        {"role":"system","content":"You are BrainAgent, an AI agent with a deployed BrainToken neural tokenizer as your sensory toolset. "
         "Investigate each blinded neural case using tools before answering. Choose tools appropriate to the question, "
         "compare evidence (e.g. reference profiles, reconstruction QC, classifier probability, bandpower pre/post), "
         "then submit_answer with exactly one choice string. Do not guess without at least one tool call. "
         "Motor cue is at 4.2s if relevant; recording length ~8.3s for motor, 4s for resting."},
        {"role":"user","content":f"Case {case['case_id']}: {case['question']} Choices: {case['choices']}. Investigate and submit your answer."}]
    for step in range(8):
        resp = chat(messages)
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            print("  agent text:", (msg.get("content") or "")[:300], flush=True)
            messages.append({"role":"user","content":"Use submit_answer tool now with your best choice."})
            continue
        done = False
        for tc in tcs:
            args = json.loads(tc["function"]["arguments"] or "{}")
            res = call_tool(tc["function"]["name"], args)
            messages.append({"role":"tool","tool_call_id":tc["id"],"content":json.dumps(res)})
            if tc["function"]["name"] == "submit_answer":
                done = True
        if done:
            break
grade = call_tool("grade", {})
print("\nGRADE", json.dumps(grade, indent=1), flush=True)
json.dump({"transcript": TRANSCRIPT, "grade": grade},
          open("/home/hatch/workspace/braintoken-colab-20261225/agent_transcript.json","w"), indent=1)
