#!/usr/bin/env python3
"""Call one BrainAgent tool on Colab: tool.py <name> '<args-json>'"""
import base64, json, os, subprocess, sys
name, args = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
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
lines = [l for l in out.stdout.splitlines() if "RESULT_JSON:" in l]
if not lines:
    print("TRANSPORT_FAIL", out.stdout[-800:], out.stderr[-300:]); sys.exit(1)
print(json.dumps(json.loads(lines[-1].split("RESULT_JSON:", 1)[1]), indent=1))
