"""VM-side serve: llama-server (chonk.cpp) IQ2_XXS mmap expert streaming on T4.
Run detached after setup.py: python3 /content/serve.py  (listens 127.0.0.1:18080)
Pitfalls: -lm mmap is mandatory (launcher -lm none OOMs 13GB RAM);
LD_LIBRARY_PATH must include /usr/lib64-nvidia or libcuda is missed;
port 8080 may already be bound on Colab boxes."""
import glob, os, subprocess, time, urllib.request

BIN = glob.glob("/content/chonk/bin/**/llama-server", recursive=True)[0]
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia:" + os.path.dirname(BIN)
cmd = [BIN, "-m", "/content/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf",
       "-c", "4096", "-cmoe", "-lm", "mmap", "--moe-cache-fit", "-fitt", "1536",
       "--host", "127.0.0.1", "--port", "18080", "-ngl", "99",
       "-fit", "off", "--special", "--parallel", "1"]
log = open("/content/server.log", "ab")
p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, start_new_session=True)
open("/content/server_pid.txt", "w").write(str(p.pid))
for _ in range(150):
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5)
        print("healthy pid", p.pid); break
    except Exception:
        time.sleep(2)
else:
    raise SystemExit("server did not become healthy; see /content/server.log")
