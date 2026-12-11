#!/usr/bin/env python3
"""snap_exact.py URL TEXT HISTORY [TURNS]: answers must not depend on what the server still holds. A chat whose client drops the reasoning (every turn
continues from a state snapshot), then each of its requests again after an unrelated request, read from scratch; the last request
twice in a row (regenerate), with its last message edited right after and from scratch. Greedy with drafts, SOLO_CALIBRATE=0: the token
ids of both ways must be equal."""
import json, sys, urllib.request
url, path, hist = sys.argv[1], sys.argv[2], int(sys.argv[3])
turns = int(sys.argv[4]) if len(sys.argv) > 4 else 4
text = open(path, encoding="utf-8", errors="replace").read()[1000:1000 + hist * 4]
Q = ["What is this document about?", "Which option in it is the most dangerous?", "Give a short example.", "Is there anything about errors?", "Summarize our conversation."]
bad = 0


def ask(m, n=400):
    b = {"messages": m, "temperature": 0, "max_tokens": n, "reasoning_effort": "low", "return_token_ids": True}
    r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as f:
        j = json.load(f)
    return j["token_ids"], j["choices"][0]["message"]["content"], j["timings"]["prompt_n"], j["usage"]["prompt_tokens"]


def other():
    ask([{"role": "user", "content": "Name a colour."}], 5)


def check(name, a, b):
    global bad
    same = a[0] == b[0]
    bad += not same
    print(f"{name}: read {a[2]} of {a[3]} tokens, from scratch {b[2]}: {'identical' if same else 'DIFFERENT'} ({len(a[0])} tokens)", flush=True)


m = [{"role": "system", "content": "You are a careful assistant."}, {"role": "user", "content": text + "\n\n" + Q[0]}]
sent, got = [], []
for k in range(turns):
    sent.append([dict(x) for x in m])
    got.append(ask(m))
    m += [{"role": "assistant", "content": got[-1][1]}, {"role": "user", "content": Q[(k + 1) % len(Q)]}]
again = ask(sent[-1])
check("the same request again", again, got[-1])
e = [dict(x) for x in sent[-1]]
e[-1]["content"] += " Be brief."
ed = ask(e)
for k in range(turns):
    other()
    check(f"turn {k + 1}", got[k], ask(sent[k]))
other()
check("last message edited", ed, ask(e))
print("snapshots:", "all identical" if not bad else f"{bad} DIFFERENT")
