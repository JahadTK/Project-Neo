#!/usr/bin/env python3
"""slots_same.py URL [--size TOKENS]: the same request sent 2 and 4 times at once (greedy; with different seeds), and a follow-up sent while
the first answer is still written. Time to first token and tokens read of each, and whether the answers are those of one request alone."""
import argparse
import json
import random
import threading
import time
import urllib.request

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("url")
ap.add_argument("--size", type=int, default=10000)
a = ap.parse_args()


def ask(msgs, out, i, seed=None, n=150):
    b = {"messages": msgs, "max_tokens": n, "reasoning_effort": "off", "stream": True, "return_token_ids": True, "temperature": 0 if seed is None else 0.9, "seed": seed or 0}
    r = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0, first, last = time.time(), None, None
    with urllib.request.urlopen(r, timeout=1800) as f:
        for line in f:
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                if first is None and d["choices"] and d["choices"][0]["delta"].get("content"):
                    first = time.time() - t0
                if d.get("timings"):
                    last = d
    out[i] = (first, last["timings"]["prompt_n"], last["token_ids"])


def doc():
    return f"[{random.random()}] " + " ".join(f"row {k}: {k * 7 % 811};" for k in range(a.size // 10)) + " Describe the pattern in this list in detail."


def together(jobs, gap=0.0):
    out = [None] * len(jobs)
    ts = [threading.Thread(target=ask, args=(m, out, i, s)) for i, (m, s) in enumerate(jobs)]
    for t in ts:
        t.start()
        time.sleep(gap)
    for t in ts:
        t.join()
    return out


bad = 0
for n in (2, 4):
    for seeds in (None, (11, 22, 33, 44)):
        m = [{"role": "user", "content": doc()}]
        got = together([(m, seeds[i] if seeds else None) for i in range(n)])
        ref = [None]
        same = True
        for i in range(n):
            ask(m, ref, 0, seeds[i] if seeds else None)  # again alone: from the snapshot at the prompt's end
            same &= ref[0][2] == got[i][2]
        bad += not same
        print(f"{n} at once, {'seeds differ' if seeds else 'greedy'}: first token after " + ", ".join(f"{x[0]:.2f}" for x in got) + " s; read " +
              ", ".join(str(x[1]) for x in got) + f" tokens; each as alone: {same}", flush=True)
m = [{"role": "user", "content": doc()}]
out = [None, None]
t1 = threading.Thread(target=ask, args=(m, out, 0, None, 600))
t1.start()
time.sleep(a.size / 1000 + 4)
ask(m + [{"role": "assistant", "content": "It is a list."}, {"role": "user", "content": "And what is in row 5?"}], out, 1, None, 60)
t1.join()
print(f"a follow-up while the answer is written: first token after {out[1][0]:.2f} s, {out[1][1]} tokens read (the first: {out[0][0]:.2f} s, {out[0][1]} read)")
raise SystemExit(bool(bad))
