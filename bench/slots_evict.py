#!/usr/bin/env python3
"""slots_evict.py URL OUT.json [--at-once N] [--convs 8] [--turns 3]: conversations of 6,000 to 13,000 tokens that share a long system
prompt take turns, N at once, on a server with little memory for parked conversations (NEO_PARK_GB=1) and storage on. Writes every answer
and how much each request read; run it with N = 1 on one server and N > 1 on another (both NEO_CALIBRATE=0), then compare the files:
  slots_evict.py --compare A.json B.json"""
import json
import os
import random
import sys
import threading
import urllib.request

if sys.argv[1] == "--compare":
    a, b = (json.load(open(x)) for x in sys.argv[2:4])
    d = [k for k in a if a[k]["text"] != b[k]["text"]]
    print(f"{len(a) - len(d)} of {len(a)} answers equal" + (f"; differ: {d}" if d else ""))
    sys.exit(bool(d))
URL, OUT = sys.argv[1], sys.argv[2]
opt = dict(zip(sys.argv[3::2], sys.argv[4::2]))
N, CONVS, TURNS = int(opt.get("--at-once", 1)), int(opt.get("--convs", 8)), int(opt.get("--turns", 3))
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "".join(open(os.path.join(HERE, "..", "engine", "src", f), encoding="utf-8").read() for f in ("ops.cu", "gemm.cu", "matvec.cu"))
SYSTEM = "You are a careful assistant.\n" + SRC[:12000]
out, lock = {}, threading.Lock()


def ask(c, h):
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"messages": h, "temperature": 0, "max_tokens": 80, "reasoning_effort": "off"}).encode(),
                               {"Content-Type": "application/json", "X-Conversation-Id": f"e{c}"})
    with urllib.request.urlopen(r, timeout=1800) as f:
        return json.load(f)


H = {c: [{"role": "system", "content": SYSTEM}] for c in range(CONVS)}
jobs = []
rng = random.Random(3)
for t in range(TURNS):
    o = list(range(CONVS))
    rng.shuffle(o)
    jobs += [(c, t) for c in o]
busy, cv = set(), threading.Condition()


def work():
    while True:
        with cv:
            while jobs and not any(c not in busy and not any(x == c and u < t for x, u in jobs) for c, t in jobs):
                cv.wait()
            if not jobs:
                return
            j = next((c, t) for c, t in jobs if c not in busy and not any(x == c and u < t for x, u in jobs))
            jobs.remove(j)
            busy.add(j[0])
        c, t = j
        body = SRC[20000 + 30000 * c:][:6000 + 3000 * c] + "\n\nWhat is the second function in this text for?" if t == 0 else f"Turn {t}: and the one after it? Name it first."
        H[c].append({"role": "user", "content": body})
        d = ask(c, H[c])
        a = d["choices"][0]["message"]["content"]
        H[c].append({"role": "assistant", "content": a})
        with cv:
            out[f"c{c} t{t}"] = {"text": a, "prompt": d["usage"]["prompt_tokens"], "read": d["timings"]["prompt_n"]}
            busy.discard(c)
            cv.notify_all()


ts = [threading.Thread(target=work) for _ in range(N)]
for t in ts:
    t.start()
for t in ts:
    t.join()
json.dump(out, open(OUT, "w"), indent=1)
print(f"{len(out)} answers, {sum(x['prompt'] for x in out.values())} prompt tokens, {sum(x['read'] for x in out.values())} read; per turn: "
      + "; ".join(f"t{t} " + " ".join(str(out[f'c{c} t{t}']["read"]) for c in range(CONVS)) for t in range(TURNS)))
