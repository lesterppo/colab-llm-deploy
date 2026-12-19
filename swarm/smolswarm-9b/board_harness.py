#!/usr/bin/env python3
"""SmolSwarm board harness: 4 parallel attempts -> shared board -> revision
-> majority vote. Own minimal protocol (not vendor code), proven 2026-12-19
on 16 own AIME-style problems: solo 10/16, swarm 11/16, R1 majority vote
already 11/16 (revision round added nothing: agents 40/64 -> 38/64 correct,
5 right-to-wrong flips vs 3 wrong-to-right), 5.58x completion tokens,
2.57x wall vs solo. Dominant failure is verbosity truncation: 55/144 calls
hit the cap (1024 solo/R1, 384 revision), 49 unparseable. The 120-word /
60-word caps in the prompts are load-bearing; do not drop them.
Assumes llama-server on 127.0.0.1:18080 (see gen.py).
"""
import json, re, time, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

SYS = ("You are a careful competition-math solver. Answer in at most 120 "
       "words: essential steps only, do not restate the problem, check "
       "arithmetic. Do not use tools. End with exactly one final line of "
       "the form \\\\boxed{integer}.")
REV_SYS = ("You are one of four agents solving the same competition-math "
           "problem. Below is the shared board with all four independent "
           "attempts. Check the other attempts for concrete errors and "
           "check your own. Change your answer only if you find a concrete "
           "error; otherwise keep it. Reply in at most 60 words and do NOT "
           "re-solve the problem from scratch. Do not use tools. End with "
           "exactly one final line of the form \\\\boxed{integer}.")

def chat(system, user, seed, max_tokens):
    body = json.dumps({"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": user}],
                       "temperature": 1.0, "top_p": 1.0, "top_k": 40,
                       "min_p": 0.0, "seed": seed,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            d = json.loads(resp.read())
        msg = d["choices"][0]["message"]
        out = msg.get("content") or ""
        if msg.get("reasoning_content"):
            out = "[reasoning]" + msg["reasoning_content"] + "\n" + out
        return {"out": out, "latency_s": round(time.time() - t, 2),
                "usage": d.get("usage", {}), "timings": d.get("timings", {}),
                "finish_reason": d["choices"][0].get("finish_reason"),
                "seed": seed}
    except Exception as e:
        return {"out": f"ERROR {e}", "latency_s": round(time.time() - t, 2),
                "usage": {}, "timings": {}, "finish_reason": "error",
                "seed": seed}

def extract(text):
    ms = re.findall(r"\\boxed\{\s*(-?[\d,]+)\s*\}", text or "")
    if ms:
        try:
            return int(ms[-1].replace(",", ""))
        except Exception:
            pass
    ms = re.findall(r"(?:final answer|answer)\s*[:=]?\s*\$?\s*(-?[\d,]+)",
                    text or "", re.I)
    if ms:
        try:
            return int(ms[-1].replace(",", ""))
        except Exception:
            pass
    return None

def vote(answers, tiebreak_answers=None):
    vals = [a for a in answers if a is not None]
    if not vals:
        return None
    c = Counter(vals); top = max(c.values())
    tied = [v for v, n in c.items() if n == top]
    if len(tied) == 1:
        return tied[0]
    if tiebreak_answers:
        tc = Counter([a for a in tiebreak_answers if a is not None])
        tied.sort(key=lambda v: (-tc.get(v, 0),
                                 answers.index(v) if v in answers else 99))
    else:
        tied.sort(key=lambda v: answers.index(v))
    return tied[0]

def run_solo(problem, i=0):
    r = chat(SYS, problem, 1000 + i, 1024)
    r["extracted"] = extract(r["out"])
    return r

def run_board(problem, i=0):
    """One problem through R1 (4 parallel) + board + R2 revision + vote."""
    t = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        r1 = list(ex.map(lambda a: chat(SYS, problem, 2000 + 10 * i + a, 1024),
                         range(4)))
    for a, r in enumerate(r1):
        r["agent"] = a; r["extracted"] = extract(r["out"])
    r1_answers = [r["extracted"] for r in r1]
    board = "\n\n".join(f"Agent {chr(65 + a)} (answer: {r['extracted']}):\n"
                        f"{r['out'][:900]}" for a, r in enumerate(r1))
    rev_user = (f"Problem: {problem}\n\nShared board:\n{board}\n\nNow give "
                "your final answer, briefly noting any concrete error you "
                "found (or that you found none).")
    with ThreadPoolExecutor(max_workers=4) as ex:
        r2 = list(ex.map(lambda a: chat(REV_SYS, rev_user, 3000 + 10 * i + a, 384),
                         range(4)))
    for a, r in enumerate(r2):
        r["agent"] = a; r["extracted"] = extract(r["out"])
    r2_answers = [r["extracted"] for r in r2]
    return {"r1": r1, "r2": r2, "r1_answers": r1_answers,
            "r2_answers": r2_answers, "r1_vote": vote(r1_answers),
            "final": vote(r2_answers, r1_answers),
            "wall_s": round(time.time() - t, 2),
            "completion_tokens": sum((r["usage"].get("completion_tokens") or 0)
                                     for r in r1 + r2)}
