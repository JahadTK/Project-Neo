#!/usr/bin/env python3
"""evict_order.py URL [PLAN]: which parked conversation goes first when memory for them runs short.

Conversations A, B, C, ... of different lengths (A about 6,000 tokens, each next one 1,000 more, so the server log's
"parked conversation of N tokens dropped" names them) take turns as PLAN says (default "A B C A D E A B C"): each letter
is one turn of that conversation, a new question after its earlier ones. For each turn it prints how much of the prompt
was read again: a conversation still parked is continued (only the new question is read); one that was dropped is read
again in full. Run the server with a small NEO_PARK_GB so that only two or three fit. Greedy, reasoning off, short answers."""
import json
import os
import sys
import urllib.request

URL = sys.argv[1].rstrip("/")
PLAN = (sys.argv[2] if len(sys.argv) > 2 else "A B C A D E A B C").split()
SRC = os.environ.get("TEXT_DIR", "/usr/lib/python3")


def corpus():
    out = []
    for d, _, fs in sorted(os.walk(SRC)):
        for f in sorted(fs):
            if f.endswith(".py"):
                try:
                    out.append(open(os.path.join(d, f), encoding="utf-8").read())
                except (OSError, UnicodeDecodeError):
                    pass
            if sum(map(len, out)) > 600000:
                return "\n".join(out)
    return "\n".join(out)


TEXT = corpus()
convs = {}


def post(msgs, cid):
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"messages": msgs, "temperature": 0, "max_tokens": 16,
                               "reasoning_effort": "off"}).encode(), {"Content-Type": "application/json", "X-Conversation-Id": cid})
    with urllib.request.urlopen(r, timeout=3600) as f:
        return json.load(f)


for turn, name in enumerate(PLAN):
    k = ord(name) - ord("A")
    if name not in convs:
        start = k * 40000
        doc = TEXT[start:start + int((6000 + 1000 * k) * 3.4)]
        convs[name] = [{"role": "user", "content": f"Conversation {name}. Read this:\n\n{doc}\n\nSay OK."}]
    else:
        convs[name].append({"role": "user", "content": f"Turn {turn}: say OK again."})
    r = post(convs[name], "evict-" + name)
    convs[name].append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
    u, t = r["usage"], r.get("timings") or {}
    read = t.get("prompt_n")
    print(json.dumps({"turn": turn, "conv": name, "prompt": u["prompt_tokens"], "read": read,
                      "kept": read is not None and read < u["prompt_tokens"] // 2}), flush=True)
with urllib.request.urlopen(URL + "/stats") as f:
    print(json.dumps({"conversations": json.load(f).get("conversations")}), flush=True)
