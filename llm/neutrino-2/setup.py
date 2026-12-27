"""Setup Neutrino-2 (Fermion Research) on a Colab T4 VM.

26.4B looped Inkling-2-Mini compressed to 4.80 GB server weights,
served by the closed fermion-research runtime. Proven 2026-12-28 on
free T4 (Tesla T4 15,360 MiB cc7.5, 12.7 GB RAM) with
fermion-research 0.3.43: doctor recognises the T4, install ~46 s,
first serve (4.80 GB weights + 136 MB draft head download + load)
ready in ~90 s, warm restart ~20-44 s. Older docs (0.3.8) claimed
Ampere+/SM80+ only — 0.3.43 runs SM75; pin the proven version.
Licence: Fermion Community License 1.1 (free research/personal;
orgs under US$1M revenue AND US$1M funding; larger = commercial).
Writes /content/neutrino2_setup_status.json.
"""
import json, subprocess, sys, time

STATUS = "/content/neutrino2_setup_status.json"
PIN = "fermion-research==0.3.43"


def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(STATUS, "w"), indent=1)
    print(d, flush=True)


t0 = time.time()
st("install", pin=PIN)
subprocess.run([sys.executable, "-m", "pip", "install", PIN],
               check=True, capture_output=True, text=True, timeout=1800)
doc = subprocess.run("timeout 240 fermion doctor", shell=True,
                     capture_output=True, text=True, timeout=300)
st("ready", doctor_rc=doc.returncode, doctor=doc.stdout[-1500:],
   setup_s=round(time.time() - t0, 1))
