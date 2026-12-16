#!/usr/bin/env python3
"""A conversation stays with its slot while a request is served there, whatever else asks for it, against a running server with
several slots (--slots), on one card or more:

  test_slots_cards.py URL [API_KEY] [--stress 400] [--take GPU]

- the same request again while the first answer is written, or while its prompt is read; a follow-up that does not wait for the
  answer; a retry after the client left; each with the other slots idle and busy. On several cards the second one goes to another
  card, which takes the conversation over: parking it away from the slot that still writes turned that answer into repeated
  words (found before 0.10.0 was released).
- --stress N: N requests from 8 clients, repeated, retried, followed up and left at random.
- --take GPU: the same while that card is taken off and added again (the server of ./neo, with two cards or more).

Every answer must have the token ids of the same request asked alone. Start the server with NEO_CALIBRATE=0: the measured step
costs, which choose the draft lengths, differ a little between two cards, and with them an answer's last bits. With a small
NEO_PARK_GB (the test of eviction) also NEO_SNAP_SPLIT=1: a follow-up whose conversation was dropped is read from its start, and
only then in the same chunks as one that goes on from the turn before.
"""
import argparse
import http.client
import json
import random
import sys
import threading
import time
import urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("key", nargs="?", default="")
ap.add_argument("--stress", type=int, default=0)
ap.add_argument("--take", type=int)
ap.add_argument("--seed", type=int, default=1)
A = ap.parse_args()
U = urllib.parse.urlparse(A.url)
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + A.key} if A.key else {})}
FAILS = 0
WORDS = "alpha river stone cloud maple tiger copper lantern meadow signal harbor violet summit pepper canyon ripple".split()


def check(name, ok, more=""):
    global FAILS
    FAILS += not ok
    print(("ok    " if ok else "FAIL  ") + name + (f"  ({more})" if more else ""), flush=True)


def words(n, seed):
    r = random.Random(f"{A.seed} {seed}")
    return " ".join(r.choice(WORDS) + str(r.randrange(100)) for _ in range(n))


def call(path, body=None):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
    c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, HEAD)
    r = c.getresponse()
    d = json.loads(r.read())
    c.close()
    return d


def ask(messages, n=300, first=None, leave=None):
    """The answer's (token ids, text). first: an event set at its first token. leave: the client goes after that many chunks."""
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "temperature": 0, "reasoning_effort": "off", "max_tokens": n,
                                                          "stream": True, "return_token_ids": True}), HEAD)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(r.read()[:300])
    ids, text, k = None, "", 0
    for line in r:
        if not line.startswith(b"data: {"):
            continue
        d = json.loads(line[6:])
        if "error" in d:
            raise RuntimeError(d["error"]["message"])
        t = d["choices"][0]["delta"].get("content") if d.get("choices") else None
        if t:
            text += t
            k += 1
            if first:
                first.set()
            if leave is not None and k >= leave:
                break
        ids = d.get("token_ids", ids)
    c.close()
    return ids, text


def user(text):
    return {"role": "user", "content": text}


def copying(n, seed):
    """A request whose answer shows at once whether the model still has its prompt."""
    return [user(words(n, seed) + "\n\nCopy the text above word for word, from the first word on. Nothing else.")]


def background(stop, seed):
    """Keeps a slot at work with requests of its own."""
    k = 0
    while not stop.is_set():
        k += 1
        try:
            ask([user(f"[{seed} {k}] " + words(60, f"bg {seed} {k}") + " Write three sentences about the sea.")], 120)
        except (OSError, RuntimeError, http.client.HTTPException):
            time.sleep(0.1)


def others(k):
    """k requests next to each other: what the slots held is set aside."""
    ts = [threading.Thread(target=ask, args=([user(words(250, f"other {time.time()} {i}") + " Say ok.")], 4)) for i in range(k)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def pair(name, m1, m2, when, leave=None):
    """m1, then m2 at `when` (writing or reading); both must get the answers they get alone."""
    want1, want2 = ask(m1), ask(m2)
    others(SLOTS)
    got, first = {}, threading.Event()

    def one():
        try:
            got[1] = ask(m1, first=first, leave=leave)
        except Exception as e:  # noqa: BLE001
            got[1] = (None, repr(e))
            first.set()
    t = threading.Thread(target=one)
    t.start()
    if when == "writing":
        first.wait(600)
        time.sleep(0.4)
    else:
        time.sleep(0.5)
    got[2] = ask(m2)
    t.join()
    bad = [k for k, w in ((1, want1), (2, want2)) if got[k][0] != w[0] and not (k == 1 and leave is not None and w[1].startswith(got[1][1]))]
    show = ""
    if bad:
        a, b = (want1 if bad[0] == 1 else want2)[1], got[bad[0]][1]
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        show = f"answer {bad}: at character {k} {b[k:k + 60]!r} instead of {a[k:k + 60]!r}"
    check(name, not bad, show)


def pairs(tag):
    for size in (150, 900):
        s = f"{tag} {size}"
        m = copying(size, s + " a")
        pair(f"{tag}: {size} words, the same request again while the answer is written", m, m, "writing")
        m = copying(size, s + " b")
        follow = m + [{"role": "assistant", "content": words(size, s + " b")[:200]}, user("Stop. Say only the third word of the text.")]
        pair(f"{tag}: {size} words, a follow-up that does not wait", m, follow, "writing")
        m = copying(size, s + " c")
        pair(f"{tag}: {size} words, a retry right after the client left", m, m, "writing", leave=12)
    m = copying(3000, f"{tag} d")
    pair(f"{tag}: the same request again while its prompt is read", m, m, "reading")
    pair(f"{tag}: another question about a text that is being read", copying(3000, f"{tag} e"),
         [user(words(3000, f"{tag} e") + "\n\nWhich word is the last one? Say only that word.")], "reading")


def stress(n, tag):
    base = [copying(k, f"{tag} {k} {i}") for k in (70, 200, 700, 1400) for i in range(3)]
    base += [m + [{"role": "assistant", "content": "ok"}, user("Now only the first ten words.")] for m in base[::3]]
    want = [ask(m, 120) for m in base]
    again = [ask(m, 120) for m in base]
    check(f"{tag}: {len(base)} requests alone, twice: the same answers", [a[0] for a in want] == [a[0] for a in again])
    left, bad, lock, done = [n], [], threading.Lock(), [0]

    def client(k):
        r = random.Random(f"{A.seed} {k} {tag}")
        while True:
            with lock:
                if not left[0]:
                    return
                left[0] -= 1
            i = r.randrange(len(base))
            try:
                if r.random() < 0.3:  # leaves, and asks again at once
                    ask(base[i], 120, leave=r.choice([1, 3, 10, 20]))
                d = ask(base[i], 120)
            except Exception as e:  # noqa: BLE001
                d = (None, repr(e))
            with lock:
                done[0] += 1
                if d[0] != want[i][0]:
                    bad.append((i, d[1][:80], want[i][1][:80]))
    ts = [threading.Thread(target=client, args=(k,)) for k in range(8)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    check(f"{tag}: {done[0]} answers with repeats, retries and clients that leave ({time.time() - t0:.0f} s): {len(bad)} wrong", not bad, f"which requests: {sorted(b[0] for b in bad)}; {bad[:2]}" if bad else "")


def cards(stop):
    """Takes the card off and adds it again, over and over."""
    n = 0
    while not stop.is_set():
        for action, left in (("unload", False), ("load", True)):
            call("/neo/cards", {"action": action, "gpu": A.take})
            t = time.time()
            while time.time() - t < 120:
                d = call("/neo/stats")
                if (A.take in [c["gpu"] for c in d["cards"]]) == left and not d["card_changes"]:
                    break
                time.sleep(0.3)
            n += 1
            time.sleep(1.5)
    print(f"      card {A.take}: {n} changes", flush=True)


st = call("/stats")
SLOTS = st["cards"]["slots"] * len(st["cards"]["cards"])
print(f"{len(st['cards']['cards'])} cards, {st['cards']['slots']} slots each", flush=True)
pairs("others idle")
stop = threading.Event()
bg = [threading.Thread(target=background, args=(stop, i), daemon=True) for i in range(max(1, SLOTS - 2))]
for t in bg:
    t.start()
pairs("others busy")
stop.set()
for t in bg:
    t.join()
if A.stress:
    stress(A.stress, "stress")
if A.take is not None:
    stop = threading.Event()
    t = threading.Thread(target=cards, args=(stop,))
    t.start()
    pairs("a card taken off and added")
    stress(A.stress or 100, "stress, a card taken off and added")
    stop.set()
    t.join()
s = call("/health")
check("nothing is left running", s["busy"] == 0 and s["waiting"] == 0, str(s))
print("FAILED" if FAILS else "all passed")
sys.exit(1 if FAILS else 0)
