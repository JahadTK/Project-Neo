#!/usr/bin/env python3
"""The list of conversations and deleting chosen ones, against a running server (./neo) with one model loaded, storing on the drive on:

  test_conversations_live.py http://127.0.0.1:8094

It makes conversations of its own and deletes only those."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
bad = 0


def ok(v, what, more=""):
    global bad
    bad += not v
    print("ok   " if v else "FAIL ", what, "" if v else more, flush=True)


def post(path, body):
    with urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as f:
        return json.load(f)


def get(path):
    with urllib.request.urlopen(URL + path, timeout=60) as f:
        return json.load(f)


def chat(messages):
    r = post("/v1/chat/completions", {"messages": messages, "max_tokens": 24, "temperature": 0, "reasoning_effort": "off"})
    return r["choices"][0]["message"]["content"], r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


def listed():
    return {c["name"]: c for c in post("/neo/conversations", {})["conversations"]}


def pick(*cs):
    return post("/neo/forget", {"pick": [{"model": c["model"], "ids": c["ids"]} for c in cs]})


stamp = f"{time.time():.3f}"
before = set(listed())
talks = {}
for word in ("apple", "bridge", "candle", "desert"):
    m = [{"role": "user", "content": f"{stamp} {word}: " + " ".join(f"{word} number {i} is here." for i in range(700)) + " Which word is repeated?"}]
    a, _ = chat(m)
    r = get("/neo/stats?requests=1")["requests"][0]
    talks[word] = (m + [{"role": "assistant", "content": a}], r["conv"], r["prompt"])
now = listed()
mine = {w: now.get(t[1]) for w, t in talks.items()}
ok(all(mine.values()), "every conversation is in the list, by the name of its request", (list(now), [t[1] for t in talks.values()]))
ok(all(c["tokens"] >= t[2] and c["ids"] and c["where"] for c, t in zip(mine.values(), talks.values())), "with its tokens and where it is", mine)
text = json.dumps(now)
ok("apple" not in text and "repeated" not in text, "and nothing of its text")
again = lambda w: chat(talks[w][0] + [{"role": "user", "content": "Say it again."}])[1]
r = pick(mine["bridge"])
ok(r["memory"] + r["stored"] >= 1, "one is deleted", r)
left = listed()
ok(talks["bridge"][1] not in left and all(talks[w][1] in left for w in ("apple", "candle", "desert")), "it alone", list(left))
ok(again("apple") > 3000, "another goes on without being read again")
ok(again("bridge") < 100, "the deleted one is read again")
old = mine["apple"]
r = pick({"model": old["model"], "ids": [i for i in old["ids"] if i[0] == "c"]})
ok(r["memory"] == 0 and talks["apple"][1] in listed(), "one that has gone on since the list was made is not deleted", r)
r = pick({"model": old["model"], "ids": ["c:0", "f:../../etc/passwd", "c:zz", "f:neo-0000000000000000"]})
ok(r == {"memory": 0, "memory_bytes": 0, "stored": 0, "stored_bytes": 0}, "other ids do nothing", r)
now = listed()
pick(*[now[t[1]] for t in talks.values() if t[1] in now])
now = listed()
ok(not [t for t in talks.values() if t[1] in now] and before <= set(now) | {None}, "several at once; those of others are still there", (before, list(now)))
print("all passed" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
