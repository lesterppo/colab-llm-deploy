"""Ask Nemotron 3.5 Decision questions (VM-side client, /v1/systemone).

Reads /content/gen_config.json if present:
  {"state": <text|object>, "questions": {"name": {"type": "noul|choice|score",
   "instructions": "...", "criteria": {...}|[...]}, ...}}
otherwise runs a proven example. Writes /content/nemotron_result.json.
Score-type exact levels are weak + overconfident (ECE 0.297) — use the
expected score / within-1, recalibrate per task. See README.md.
"""
import json, os, urllib.request

DEFAULT = {
    "state": {"ticket": "The service is down and all users are affected."},
    "questions": {
        "team": {"type": "choice",
                 "instructions": "Which team should handle this ticket?",
                 "criteria": {"billing": "Payments and invoices",
                              "operations": "Service outages"}},
        "urgent": {"type": "noul",
                   "instructions": "Does the ticket need urgent attention?"},
    },
}
cfg = json.load(open("/content/gen_config.json")) if os.path.exists(
    "/content/gen_config.json") else DEFAULT
body = json.dumps({"model": "nemotron-decision", **cfg}).encode()
req = urllib.request.Request("http://127.0.0.1:18080/v1/systemone", data=body,
                             headers={"Content-Type": "application/json"})
ans = json.load(urllib.request.urlopen(req, timeout=300))
json.dump(ans, open("/content/nemotron_result.json", "w"), indent=1)
print(json.dumps(ans, indent=1))
