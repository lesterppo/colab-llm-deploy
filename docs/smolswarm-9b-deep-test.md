# SmolSwarm-9B deep test — 2026-12-19 (GREEN, free T4)

`HuggingFaceSwarms/SmolSwarm-9B-GGUF` @ `610fb7db8056e97f54ee9ade9e97d038504cda4b`,
`SmolSwarm-9B-Q8_0.gguf` 9,527,502,048 B (Apache-2.0), llama.cpp b12847
official Ubuntu CUDA12 prebuilt, `-ngl 99 -c 65536 -np 4 -ctk q8_0
-ctv q8_0 -fa on --jinja --reasoning off`, vendor sampling T1.0/top-p
1.0/top-k 40/min-p 0. Tesla T4 15360 MiB cc7.5. VRAM after load / peak
observed **9,819 MiB**. Worker: `swarm/smolswarm-9b/gen.py` +
`board_harness.py` (manual, unwired).

Live sample: 17x24 -> one-line solution, `\boxed{408}`, 59 completion
tokens, 3.18 s, decode 20.8 tok/s.

## Protocol (own minimal harness)
16 own AIME-style problems with verified integer answers. Solo: 1 call,
1024 max tokens. Swarm: 4 independent parallel attempts (1024 each) ->
board (answers + first 900 chars of each solution) -> each agent revises
only on concrete error (384 tokens, 60-word cap, no re-solve) -> majority
vote of revised answers (tie: R1 vote count, then earliest agent).
Solver prompt caps answers at 120 words, `\boxed{integer}` ending.
Seeds solo 1000+i, R1 2000+10i+agent, revision 3000+10i+agent.

## Results
| | solo | swarm |
|---|---|---|
| correct | **10/16** (0.625) | **11/16** (0.688) |
| completion tokens | 12,154 | 67,792 (**5.58x**) |
| wall total | 628 s | 1,617 s (2.57x) |
| per problem | 760 tok / 39.3 s | 4,237 tok / 101.0 s |

R1 majority vote already 11/16; R1 unanimous 10 problems, R2 unanimous
11. **Revision round added nothing**: individual agents 40/64 correct in
R1 -> 38/64 after revision; flips 5 right-to-wrong, 3 wrong-to-right,
5 wrong-to-wrong, 51 unchanged. Decode 19.6 tok/s solo mean, 13.9 mean
across all (parallel) calls.

## Dominant failure: verbosity truncation (pitfall 27)
55/144 calls truncated or errored (`finish_reason != stop`), 49
unparseable (no boxed answer). First run at 768/384 truncated all 9
calls on problem 1; relaunched at 1024/384 with word caps. Even then
agents re-solve in revision and truncate at 384 despite the 60-word
no-resolve instruction. Failures are budget exhaustion, not primarily
wrong reasoning.

Verdict: GREEN as a T4 swarm worker; the measured gain over solo is
parallel sampling + voting (+1/16 at 5.58x tokens), not the board
revision. Prefer more R1 samples / larger per-call budgets over revision
rounds. n=16 own problems — directional, not a benchmark claim.
