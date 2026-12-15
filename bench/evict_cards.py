#!/usr/bin/env python3
"""evict_cards.py URL SERVER_LOG [TURNS] [SEED]: the eviction order with several cards sharing one conversation store.

Eight conversations (A about 6,000 tokens, each next one 1,000 more) take TURNS turns (default 40) in a seeded random
order, one request at a time; the server routes each to a card. Run it with a small NEO_PARK_GB so that memory runs short.
After each turn it reads the server log for "parked conversation of N tokens dropped" (or "stored"), names the
conversation by its length, and checks it against the rule: the conversation used longest ago, among all parked ones on
any card, goes first ("right"; and "right_by_park_time", the engine's own measure, which counts a conversation as used
when it was parked: on several cards that can be later than its last request). Prints each turn (card, read again or continued) and each eviction (right or wrong, and which one
the rule would have taken), then the counts. Greedy, reasoning off, short answers."""
import json
import os
import random
import re
import sys
import urllib.request

URL, LOG = sys.argv[1].rstrip("/"), sys.argv[2]
TURNS = int(sys.argv[3]) if len(sys.argv) > 3 else 40
RNG = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
SRC = os.environ.get("TEXT_DIR", "/usr/lib/python3")
NAMES = "ABCDEFGH"


def corpus():
    out = []
    for d, _, fs in sorted(os.walk(SRC)):
        for f in sorted(fs):
            if f.endswith(".py"):
                try:
                    out.append(open(os.path.join(d, f), encoding="utf-8").read())
                except (OSError, UnicodeDecodeError):
                    pass
            if sum(map(len, out)) > 800000:
                return "\n".join(out)
    return "\n".join(out)


TEXT = corpus()
msgs, size, last_used, running, parked_at = {}, {}, {}, {}, {}
log_at = os.path.getsize(LOG)
right = wrong = right_park = 0
NEW_LOG = [False]  # the engine logs its eviction decisions (0.8.0)


def post(m, cid):
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"messages": m, "temperature": 0, "max_tokens": 8,
                               "reasoning_effort": "off"}).encode(), {"Content-Type": "application/json", "X-Conversation-Id": cid})
    with urllib.request.urlopen(r, timeout=3600) as f:
        return json.load(f)


def card_of(prompt_tokens):
    """The card that served the latest request with this prompt length (requests may run at the same time)."""
    with urllib.request.urlopen(URL + "/neo/stats?requests=10") as f:
        reqs = json.load(f).get("requests") or []
    return next((r.get("card") for r in reqs if r.get("prompt") == prompt_tokens), reqs[0].get("card") if reqs else None)


# Phase 1: E (long, with a long answer) keeps one card busy while A, B and C are read on the other, one after another, so
# the oldest conversations are parked on that card. Phase 2 (one request at a time, so the first card serves them) fills
# memory with newer ones: a card short of memory must then evict A, B and C from the other card first.
import threading
busy_done = threading.Event()


def keep_busy():
    k = NAMES.index("E")
    doc = TEXT[k * 60000:k * 60000 + int(11000 * 3.4)]
    m = [{"role": "user", "content": f"Conversation E. Read this:\n\n{doc}\n\nNow write a long essay about it."}]
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps({"messages": m, "temperature": 0, "max_tokens": 2500,
                               "reasoning_effort": "off"}).encode(), {"Content-Type": "application/json", "X-Conversation-Id": "busy-E"})
    with urllib.request.urlopen(r, timeout=3600) as f:
        u = json.load(f)["usage"]
    BUSY.update(tokens=u["prompt_tokens"] + u["completion_tokens"], card=card_of(u["prompt_tokens"]))
    busy_done.set()


BUSY = {}


threading.Thread(target=keep_busy, daemon=True).start()
import time
time.sleep(3)
order = ["A", "B", "C"] + ["D", "F", "G", "H"] + [RNG.choice(NAMES) for _ in range(max(0, TURNS - 7))]
first_phase = 3
for turn, name in enumerate(order):
    if turn == first_phase:
        busy_done.wait()
        last_used["E*"] = first_phase - 0.5  # the busy conversation ended after A, B and C; it stays on its card until that card serves another
        size["E*"] = BUSY["tokens"]
        for c, n in list(running.items()):
            if c == BUSY["card"]:
                last_used[n] = last_used.get(n, -1)
        running[BUSY["card"]] = "E*"
        print(json.dumps({"busy": "E*", "card": BUSY["card"], "tokens": BUSY["tokens"]}), flush=True)
    k = NAMES.index(name)
    if name not in msgs:
        doc = TEXT[k * 60000:k * 60000 + int((6000 + 1000 * k) * 3.4)]
        msgs[name] = [{"role": "user", "content": f"Conversation {name}. Read this:\n\n{doc}\n\nSay OK."}]
    else:
        msgs[name].append({"role": "user", "content": f"Turn {turn}: say OK again."})
    # before the request: which conversations are parked (used before, not running on a card) and how old
    parked_before = {n for n in last_used if n != name and n not in running.values()}
    r = post(msgs[name], "cards-" + name)
    card = card_of(r["usage"]["prompt_tokens"])
    msgs[name].append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
    u, t = r["usage"], r.get("timings") or {}
    size[name] = u["prompt_tokens"] + u["completion_tokens"]
    for c, n in list(running.items()):
        if n == name:
            del running[c]
    if card in running and running[card] != name:
        parked_at[running[card]] = turn  # the card's last conversation is parked now
    running[card] = name
    last_used[name] = turn
    read = t.get("prompt_n")
    print(json.dumps({"turn": turn, "conv": name, "card": card, "prompt": u["prompt_tokens"], "read": read,
                      "continued": read is not None and read < u["prompt_tokens"] // 2}), flush=True)
    with open(LOG, encoding="utf-8", errors="replace") as f:
        f.seek(log_at)
        new = f.read()
        log_at = f.tell()
    # 0.8.0 logs each eviction when it is decided ("evicted: ..., by PATH: dropped|to the drive"); before, only "dropped"
    # at the decision and "stored" when the drive's writer had finished, which can be a turn or more later
    DECIDED = re.compile(r"evicted: parked conversation of (\d+) tokens, last used ([0-9.]+) s ago, card (\d+), by ([^:]+): "
                         r"(dropped|to the drive) \(memory ([0-9.]+) GB used, ([0-9.]+) GB being written")
    found = list(DECIDED.finditer(new)) if DECIDED.search(new) or NEW_LOG[0] else list(re.finditer(r"conversation of (\d+) tokens (dropped|stored)", new))
    NEW_LOG[0] = NEW_LOG[0] or bool(DECIDED.search(new))
    for m in found:
        n_tok = int(m.group(1))
        who = min(size, key=lambda n: abs(size[n] - n_tok))
        cands = sorted((last_used[n], n) for n in parked_before if n in last_used)
        oldest = cands[0][1] if cands else None
        ok = who == oldest
        right += ok
        wrong += not ok
        # the engine's own measure: when a conversation was parked (it stays on its card until that card serves another)
        by_park = sorted((parked_at.get(n, last_used[n]), n) for n in parked_before if n in last_used)
        right_park += bool(by_park) and who == by_park[0][1]
        extra = {}
        if m.re is DECIDED:
            extra = {"how": m.group(5), "by": m.group(4), "age_s": float(m.group(2)), "card": int(m.group(3)),
                     "used_gb": float(m.group(6)), "writing_gb": float(m.group(7))}
        print(json.dumps(dict({"evicted": who, "tokens": n_tok, "how": m.group(2), "oldest_parked": oldest,
                               "parked_by_age": [n for _, n in cands], "right": ok}, **extra)), flush=True)
        if who in parked_before:
            parked_before.discard(who)
        last_used.pop(who, None)
print(json.dumps({"evictions": right + wrong, "right": right, "wrong": wrong, "right_by_park_time": right_park}), flush=True)
