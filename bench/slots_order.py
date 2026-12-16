#!/usr/bin/env python3
"""slots_order.py URL OUT.json [alone]: four prompts of 3,000 to 14,000 tokens and two writers, together (or one at a time with "alone"); the
tokens and logprobs of every answer go to OUT. Run it on a fresh server for each --prompt-order and --balance (NEO_CALIBRATE=0), then:
  slots_order.py --compare A.json B.json ..."""
import json
import sys
import threading
import urllib.request

if sys.argv[1] == "--compare":
    a = json.load(open(sys.argv[2]))
    for f in sys.argv[3:]:
        b = json.load(open(f))
        print(f"{f}: {sum(x == y for x, y in zip(a, b))} of {len(a)} answers the same, to the last bit of their logprobs")
    sys.exit(any(json.load(open(f)) != a for f in sys.argv[3:]))
URL, OUT, ALONE = sys.argv[1], sys.argv[2], "alone" in sys.argv[3:]
P = [f"[{i}] " + " ".join(f"row {k}: {k * (i + 3) % 811};" for k in range(400 + 500 * i)) + " Describe the pattern in two sentences." for i in range(4)]
P += ["Write a Python class for a priority queue with tests.", "Tell a short story about a ferry in the fog."]
out = [None] * len(P)


def ask(i):
    b = {"messages": [{"role": "user", "content": P[i]}], "max_tokens": 80 if i < 4 else 400, "temperature": 0.8 if i % 2 else 0, "seed": i, "reasoning_effort": "off",
         "return_token_ids": True, "logprobs": True, "top_logprobs": 2}
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=1800) as f:
        d = json.load(f)
    out[i] = [d["token_ids"], d["choices"][0]["logprobs"]]


if ALONE:
    for i in range(len(P)):
        ask(i)
else:
    ts = [threading.Thread(target=ask, args=(i,)) for i in (4, 5, 3, 2, 1, 0)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
json.dump(out, open(OUT, "w"))
print(f"{len(out)} answers")
