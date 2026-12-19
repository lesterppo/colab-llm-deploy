# SmolSwarm-9B — GGUF swarm worker (batch, not served)

`HuggingFaceSwarms/SmolSwarm-9B-GGUF` @ `610fb7d`, Q8_0 (9.53 GB,
Apache-2.0): 9B model meant to run as a multi-agent swarm. **GREEN on
free T4 2026-12-19**. Manual VM-side worker, not wired into deploy.py
(single-slot catalog serving does not fit the 4-slot board protocol).
Deep test: [docs/smolswarm-9b-deep-test.md](../../docs/smolswarm-9b-deep-test.md).

## Run it
Upload `gen.py` + `board_harness.py` + `/content/smolswarm_config.json`
(`{"problems":[{"name":...,"problem":...,"answer":...}],"mode":"swarm"}`),
exec_detach, read the JSON. `mode:"solo"` for the single-agent baseline.

## Load-bearing rules
- llama.cpp **b12847** prebuilt CUDA + cudart, `-ngl 99 -c 65536 -np 4
  -ctk q8_0 -ctv q8_0 -fa on --jinja --reasoning off`, vendor sampling
  **T1.0 / top-p 1.0 / top-k 40 / min-p 0**. VRAM **9,819 MiB**.
  `LD_LIBRARY_PATH` incl. cudart dir + `/usr/lib64-nvidia` or silent CPU
  fallback (pitfall 22); gen.py hard-fails if VRAM <1 GB after health.
- **Verbosity truncation is the dominant failure** (pitfall 27):
  55/144 calls hit the cap (1024 solo/R1, 384 revision), 49 unparseable.
  The 120-word solver / 60-word revision caps in board_harness.py are
  load-bearing; first run at 768 tokens truncated 9/9 calls on problem 1.
  Budget generously or expect truncation, not wrong answers.
- Board protocol (own minimal harness): 4 independent parallel attempts
  -> board (answers + first 900 chars each) -> revise only on concrete
  error -> majority vote (tie: R1 vote count, then earliest agent).

## Measured (2026-12-19, 16 own AIME-style problems, verified answers)
Solo **10/16**, swarm **11/16**, R1 majority vote already 11/16 —
**revision round added nothing** (agents 40/64 -> 38/64 correct;
5 right-to-wrong vs 3 wrong-to-right flips). Cost: **5.58x** completion
tokens (67,792 vs 12,154), 2.57x wall (101 vs 39 s/problem); decode
~19.6 tok/s solo, 13.9 mean across parallel calls. Verdict: the gain is
parallel sampling + voting, not the board/revision; spend tokens on
more R1 samples before adding revision rounds. Own-problem set, n=16 —
directional, not a benchmark claim. Wrapper assembled from the proven
VM driver, not re-run as wrapper.
