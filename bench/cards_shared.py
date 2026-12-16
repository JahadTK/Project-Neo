#!/usr/bin/env python3
"""cards_shared.py URL [--agents 2,3] [--turns 4]: agents with the same system prompt and tools (more than 512 tokens alike at the start) and
work of their own, at the same time, on a server with several cards. Time to first token and tokens read in every turn: does one wait for
another while a card is free, and does each go on where its conversation is? Last, the same request twice at once."""
import argparse
import json
import random
import threading
import time
import urllib.request

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("url")
ap.add_argument("--agents", default="2,3")
ap.add_argument("--turns", type=int, default=4)
a = ap.parse_args()
TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"Tool number {i}: reads, writes or searches files of kind {i} in the project and returns "
          "the lines that match, with their numbers, or an error that says what is wrong", "parameters": {"type": "object", "properties": {
              "path": {"type": "string", "description": "the file"}, "pattern": {"type": "string", "description": "what to look for"}}, "required": ["path"]}}} for i in range(12)]
SYSTEM = {"role": "system", "content": "You are a careful programming assistant. Answer in plain text unless a tool is needed."}


def ask(msgs, n=300):
    b = {"messages": msgs, "tools": TOOLS, "max_tokens": n, "temperature": 0, "reasoning_effort": "off", "stream": True}
    r = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0, first, last, text = time.time(), None, None, ""
    with urllib.request.urlopen(r, timeout=1800) as f:
        for line in f:
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                if d.get("choices"):
                    x = d["choices"][0]["delta"]
                    if first is None and (x.get("content") or x.get("tool_calls")):
                        first = time.time() - t0
                    text += x.get("content") or ""
                if d.get("timings"):
                    last = d
    return first, last["timings"]["prompt_n"], last["usage"]["prompt_tokens"], text


def agent(i, out, tag):
    h = [SYSTEM, {"role": "user", "content": f"[{tag} {i}] Here is file {i}: " + " ".join(f"{(k * (i + 3)) % 997}" for k in range(900)) + " Explain, without tools, how to sort it, in detail."}]
    for k in range(a.turns):
        first, read, size, text = ask(h)
        out[i].append((first, read, size))
        h += [{"role": "assistant", "content": text}, {"role": "user", "content": f"Good. Now explain variant {k + 2}, again in detail and without tools."}]


for n in (int(x) for x in a.agents.split(",")):
    out = [[] for _ in range(n)]
    tag = random.random()
    ts = [threading.Thread(target=agent, args=(i, out, tag)) for i in range(n)]
    for t in ts:
        t.start()
        time.sleep(0.3)
    for t in ts:
        t.join()
    print(f"{n} agents with the same tools:")
    for i, o in enumerate(out):
        print(f"  agent {i}: first token after " + ", ".join(f"{x[0]:.2f}" for x in o) + " s; read " + ", ".join(f"{x[1]} of {x[2]}" for x in o), flush=True)
h = [SYSTEM, {"role": "user", "content": f"[{random.random()}] " + " ".join(str(k * 7 % 997) for k in range(900)) + " Explain in detail how to sort these."}]
res = [None, None]
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, ask(h, 600))) for i in range(2)]
for t in ts:
    t.start()
for t in ts:
    t.join()
print("the same request twice at once: first token after " + ", ".join(f"{x[0]:.2f}" for x in res) + " s; read " + ", ".join(str(x[1]) for x in res))
