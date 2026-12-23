#!/usr/bin/env python3
"""Install Strata Terminal (official release installer). VM-side, stdlib only.
Proven 2026-12-23 on free Colab T4: Terminal 0.1.92 / strata 0.2.40, ~10 s."""
import subprocess, sys
cmd = ("cd /content && curl -fsSL --connect-timeout 15 --max-time 120 "
       "https://github.com/Niko1221/Strata/releases/latest/download/install.sh "
       "-o install.sh && sh install.sh")
p = subprocess.run(cmd, shell=True)
if p.returncode:
    sys.exit(p.returncode)
subprocess.run("export PATH=$HOME/.local/bin:$PATH; strata --version", shell=True)
print("SETUP_OK")
