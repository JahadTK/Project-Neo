#!/usr/bin/env python3
"""ctx_limit.py URL TEXT: what happens at the context limit. Prompts just below and above the limit (plain and streamed),
an answer that runs into the limit, the next turn of that conversation, then a normal request. The server must answer
each with a clean error or stop and keep running."""
import json, sys, urllib.request, urllib.error
url, path = sys.argv[1], sys.argv[2]
text = open(path, encoding="utf-8", errors="replace").read()


def post(p, body, stream=False):
    r = urllib.request.Request(url + p, json.dumps(dict(body, stream=stream)).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=7200) as f:
            if stream:
                ev = [l[6:] for l in f.read().decode().split("\n") if l.startswith("data: ")]
                return 200, ev
            return 200, json.load(f)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def stats():
    with urllib.request.urlopen(url + "/stats") as f:
        return json.load(f)


ctx = stats()["n_ctx"]
word = " one two three four five six seven eight nine ten"  # 10 tokens
def prompt(n):  # exactly n tokens
    return (word * (n // 10 + 1)) if n % 10 == 0 else word * (n // 10) + " one" * (n % 10)


def count(p):
    c, j = post("/v1/completions", {"prompt": p, "max_tokens": 1, "temperature": 0})
    return c, j


c, j = count(word * 20)
per = j["usage"]["prompt_tokens"] / 20
print("tokens per word group", per)
g = lambda n: word * int(n / per) + " one" * int(n - int(n / per) * per)
for stream in (False, True):
    for over in (0, 1, 5000):
        n = ctx - 20 + over
        c, j = post("/v1/completions", {"prompt": g(n), "max_tokens": 50, "temperature": 0}, stream)
        print(f"prompt {n} of {ctx}, stream={stream}: HTTP {c}", json.dumps(j)[:230], flush=True)
# an answer that hits the limit
room = 600
c, j = post("/v1/completions", {"prompt": text[:20000] + g(1), "max_tokens": 1, "temperature": 0})
p = g(ctx - room)
c, j = post("/v1/completions", {"prompt": p, "max_tokens": 5000, "temperature": 0, "ignore_eos": True, "loop_guard": "off"})
print("answer into the limit: HTTP", c, j.get("usage"), j["choices"][0]["finish_reason"], flush=True)
c, j2 = post("/v1/completions", {"prompt": p + j["choices"][0]["text"] + " and then", "max_tokens": 50, "temperature": 0})
print("next turn: HTTP", c, json.dumps(j2)[:230], flush=True)
c, ev = post("/v1/completions", {"prompt": p, "max_tokens": 5000, "temperature": 1.0, "ignore_eos": True, "loop_guard": "off"}, True)
print("streamed answer into the limit: HTTP", c, "events", len(ev), "last", ev[-2][:300], flush=True)
c, j = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 17 * 3? Number only."}], "temperature": 0,
                                     "reasoning_effort": "none", "max_tokens": 20})
print("normal request after: HTTP", c, j["choices"][0]["message"]["content"], flush=True)
s = stats()
print(f"VRAM free {s['vram_free'] >> 20} MiB, at start {s['vram_free_at_start'] >> 20} MiB, same: {s['vram_free'] == s['vram_free_at_start']}")
