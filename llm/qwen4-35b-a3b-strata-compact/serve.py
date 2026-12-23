#!/usr/bin/env python3
"""Launch Qwen4-35B-A3B Compact (Strata) on 127.0.0.1:18080. VM-side.
First run downloads ~27.2 GB (Compact v3 15.26 + PLE Q4 11.52 + MTP 0.38
+ Vision 0.89 fetched even with --vision off) and converts .strata->GGUF:
~17 min total on free T4. Warm relaunch ~110 s. Writes /content/serve_status.json.
PITFALLS: port 8080 is Colab's own node app (launch fails rc6 AFTER setup);
--family qwen4-35b-a3b is mandatory (--model Compact alone = NemoChonk 95B);
force --ple q4 (Q8 PLE 21.76 GB cannot fit 12 GiB RAM)."""
import subprocess, json, time, urllib.request, sys
S = "/content/serve_status.json"; st = {"phase": "starting"}
def bank():
    with open(S, "w") as f: json.dump(st, f, indent=1)
    print(st, flush=True)
cmd = ("export PATH=$HOME/.local/bin:$PATH; strata launch --family qwen4-35b-a3b "
       "--model Compact --ple q4 --context 32k --vision off --parallel 1 "
       "--thinking off --mtp auto --access local --port 18080 --no-tui --yes --output json")
st["cmd"] = cmd; bank(); t0 = time.time()
p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=3600)
st.update(rc=p.returncode, secs=round(time.time() - t0, 1),
          stdout=p.stdout[-4000:], stderr=p.stderr[-4000:]); bank()
for _ in range(90):
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/v1/models", timeout=5) as r:
            st.update(phase="ready", models=r.read().decode()[:2000],
                      ready_secs=round(time.time() - t0, 1)); bank(); break
    except Exception as e:
        st.update(phase="waiting", err=str(e)[:200]); bank(); time.sleep(10)
print("SERVE", st["phase"]); sys.exit(0 if st["phase"] == "ready" else 1)
