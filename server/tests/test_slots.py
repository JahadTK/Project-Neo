#!/usr/bin/env python3
"""Several conversations on one card (--slots), against a running server:

  test_slots.py URL [API_KEY] [--n 4]

- exact: the same requests, one at a time and all together, must give the same tokens and the same logprobs to the last bit
  (greedy and seeded; chat, tool call, constrained JSON, the loop guard on), also while a long prompt is read next to them.
  Start the server with NEO_CALIBRATE=0: the measured step costs then do not choose other draft lengths between two starts.
- secrets: conversations with a different secret each, side by side, over several turns, with clients that leave in the middle;
  every answer must hold its own secret and none of the others'.
"""
import argparse
import http.client
import json
import random
import threading
import time
import urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("key", nargs="?", default="")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--save", help="only the conversations with secrets, one at a time, their answers to this file")
ap.add_argument("--check", help="the same conversations together, next to clients that leave, against a --save file of another start "
                "of the server (the same server would go on from what it kept of the first run, in other chunks)")
A = ap.parse_args()
U = urllib.parse.urlparse(A.url)
FAILS = 0


def check(name, ok, more=""):
    global FAILS
    FAILS += not ok
    print(("ok    " if ok else "FAIL  ") + name + (f"  ({more})" if more else ""), flush=True)


def ask(body, leave_after=None):
    """The answer's JSON; leave_after: stream, and close the connection after that many seconds (returns None)."""
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=1200)
    h = {"Content-Type": "application/json"}
    if A.key:
        h["Authorization"] = "Bearer " + A.key
    if leave_after is not None:
        body = dict(body, stream=True)
    c.request("POST", "/v1/chat/completions", json.dumps(body), h)
    if leave_after is not None:
        time.sleep(leave_after)
        c.sock.shutdown(2)
        c.close()
        return None
    r = c.getresponse()
    d = json.loads(r.read())
    if r.status != 200:
        raise RuntimeError(d)
    return d


def together(bodies):
    out = [None] * len(bodies)

    def run(i):
        try:
            out[i] = ask(bodies[i])
        except Exception as e:  # noqa: BLE001
            out[i] = {"error": repr(e)}
    ts = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def essence(d):
    """What must be equal: the token ids, every logprob as printed (repr of the float), the finish reason."""
    if "error" in d:
        return d
    ch = d["choices"][0]
    return {"ids": d["token_ids"], "logprobs": ch.get("logprobs"), "finish": ch["finish_reason"]}


def msg(text, **kw):
    return dict({"messages": [{"role": "user", "content": text}], "max_tokens": 160, "temperature": 0, "reasoning_effort": "off",
                 "return_token_ids": True, "logprobs": True, "top_logprobs": 3}, **kw)


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "town", "schema": {"type": "object", "properties": {
    "name": {"type": "string"}, "population": {"type": "integer"}, "sights": {"type": "array", "items": {"type": "string"}, "maxItems": 4}},
    "required": ["name", "population", "sights"], "additionalProperties": False}}}


def cases(tag):
    """tag: text that keeps one round's prompts apart from another's, so that every request is read from its start."""
    return [
        msg(f"[{tag}] Write a Python function that merges two sorted lists, with a docstring and a test."),
        msg(f"[{tag}] Write a short story about a clockmaker.", temperature=0.9, top_p=0.95, seed=11),
        msg(f"[{tag}] What is the weather in Paris for the next three days?", tools=TOOLS),
        msg(f"[{tag}] Describe a small town in Norway.", response_format=SCHEMA, temperature=0.7, seed=5),
        msg(f"[{tag}] Repeat this line eight times exactly: the quick brown fox jumps over the lazy dog near the river bank.", max_tokens=200),
        msg(f"[{tag}] Explain why the sky is blue in five sentences.", reasoning_effort="low", temperature=0.8, seed=99),
        msg(f"[{tag}] Text: " + " ".join(f"item {i * 37 % 1009} costs {i * 91 % 997} euros;" for i in range(900)) + " Which item is listed first?"),
        msg(f"[{tag}] Write a C function that reverses a string in place and explain it.", draft=False, max_tokens=60),
    ]


def exact():
    # a conversation is parked or kept after it ends: a new tag for each way of running makes every request start from nothing,
    # and the tags have the same tokens in the same places but one digit
    n = A.n
    for r in range(A.rounds):
        base = cases(f"run {r}")
        ref = [essence(ask(b)) for b in base]
        # the same prompts again: nothing is left of them
        flush()
        order = list(range(len(base)))
        random.Random(r).shuffle(order)
        bad = []
        for i in range(0, len(order), n):
            part = order[i:i + n]
            for k, d in zip(part, together([base[k] for k in part])):
                if essence(d) != ref[k]:
                    bad.append(k)
        check(f"round {r}: {len(base)} requests alone and {n} at a time: the same tokens and logprobs", not bad, f"differ: {bad}" if bad else "")
        flush()
        long = msg(f"[long {r}] " + " ".join(f"line {i}: {i * i % 7919} and {i * 31 % 613}." for i in range(1600)) + " What is in line 12?", max_tokens=8)
        res = together([long, base[1], base[3]][:max(2, n)])
        check(f"round {r}: the same while a long prompt is read", essence(res[1]) == ref[1] and (n < 3 or essence(res[2]) == ref[3]))
        flush()
        # several prompts at once, then each again alone (from the snapshot at its end: the state the first read left, so this covers
        # the steps after it; bench/slots_order.py compares the reads themselves across servers)
        ps = [msg(f"[several {r} {i} {random.random()}] " + " ".join(f"row {k}: {k * (i + 3) % 811};" for k in range(700 + 500 * i)) + " Which row is last?", max_tokens=40)
              for i in range(min(4, max(2, n)))]
        both = together(ps)
        again = [ask(p) for p in ps]
        check(f"round {r}: {len(ps)} prompts read together: the same answers as asked again alone", [essence(x) for x in both] == [essence(x) for x in again])
        flush()


def flush():
    """Other prompts through every slot, then the parked conversations are no longer asked for: a request only continues from a
    conversation that shares its start, so the test's tags must differ between two runs that should both start from nothing. The server
    keeps conversations, which is allowed to change nothing either: a request continued from its own snapshot gives the same tokens."""
    together([msg(f"filler {random.random()}: say yes.", max_tokens=4) for _ in range(A.n)])


def secrets():
    """(Every conversation is long enough to be set aside when others take its slot, so it always goes on from where it was: one
    of less than 256 tokens is read again, in other chunks, as it always was, and its last bits may then differ.)
    Conversations with a secret each, together, next to clients that leave: nobody else's secret in an answer, and with --check
    word for word the answers of the conversations alone."""
    n = min(6, A.n + 1)
    words = ["PELICAN", "GRANITE", "SAFFRON", "TUNDRA", "COBALT", "MARZIPAN", "ORCHARD", "VELVET"]
    run = 4711

    def talk(i, out):
        w = f"{words[i]}-{(run * 7 + i * 1237) % 9000 + 1000}"
        h = [{"role": "user", "content": f"The parcel label says {w}. " + f"Some notes of person {i}: " + f"alpha {i} beta. " * (60 + 300 * (i % 3)) + "Reply with OK."}]
        for turn in range(5):
            d = ask({"messages": h, "max_tokens": 120, "temperature": 0, "reasoning_effort": "off"})
            a = d["choices"][0]["message"]["content"] or ""
            h.append({"role": "assistant", "content": a})
            out.append([a, d["timings"]["prompt_n"]])  # and how much was read: where the conversation was taken up again
            h.append({"role": "user", "content": f"Question {turn}: what does the parcel label say? Answer with it, then write two sentences about the word."})

    if A.save:
        alone = [[] for _ in range(n)]
        for i in range(n):
            talk(i, alone[i])
        json.dump(alone, open(A.save, "w", encoding="utf-8"))
        return
    alone = json.load(open(A.check, encoding="utf-8")) if A.check else [[] for _ in range(n)]
    stop = threading.Event()

    def leavers():
        k = 0
        while not stop.is_set():
            k += 1
            w = words[6 + k % 2]
            try:
                ask(msg(f"The password is {w}. " + f"x{k} y. " * (40 * (k % 60)) + " Write a long poem about the password.", max_tokens=2000),
                    leave_after=random.choice([0.05, 0.3, 1.0, 2.0]))
            except Exception:  # noqa: BLE001
                pass
    both = [[] for _ in range(n)]
    ts = [threading.Thread(target=talk, args=(i, both[i])) for i in range(n)]
    lv = threading.Thread(target=leavers)
    for t in ts:
        t.start()
    lv.start()
    for t in ts:
        t.join()
    stop.set()
    lv.join()
    other = [(i, k, x) for i in range(n) for k, (a, _) in enumerate(both[i]) for j, x in enumerate(words) if j != i and x in a.upper()]
    own = sum(words[i] in a for i in range(n) for a, _ in both[i][1:])
    check(f"secrets: {5 * n} answers next to clients that leave: none with another's secret", not other, str(other[:3]) if other else f"{own} of {4 * n} name their own")
    if not A.check:
        return
    print("      read per turn, alone: " + " | ".join(" ".join(str(r) for _, r in x) for x in alone), flush=True)
    print("      read per turn, here:  " + " | ".join(" ".join(str(r) for _, r in x) for x in both), flush=True)
    moved = [(i, k) for i in range(n) for k in range(5) if len(both[i]) > k and alone[i][k][1] != both[i][k][1]]
    check("secrets: every turn goes on from the same point as alone", not moved, f"(conversation, turn): {moved}" if moved else "")
    # a turn after one that went on from another point is not comparable: the same tokens read in other chunks give other last bits
    diff = [(i, k, alone[i][k], both[i][k]) for i in range(n) for k in range(5) if len(both[i]) <= k or alone[i][k] != both[i][k]]
    check(f"secrets: the {5 * n} answers are those of the conversations alone", not diff, str(diff[:2]) if diff else "")


def stays():
    """A short conversation goes on in the slot that holds it, though its routing key changes with every turn, next to another one."""
    hs = [[{"role": "user", "content": f"[{random.random()}] My name is {w}. Say hello."}] for w in ("Ada", "Ben")]
    read, broken = [[], []], []
    for turn in range(5):
        for h, r in zip(hs, read):
            # (an answer cut off right after a blank line comes back without it, and is read again: not what this is about)
            d = ask({"messages": h, "max_tokens": 400, "temperature": 0, "reasoning_effort": "off"})
            r.append(d["timings"]["prompt_n"])
            # an answer with half a character in it (the model wrote a byte that is none by itself, or was cut off inside one) comes
            # back with U+FFFD in its place, which is another token: that turn is rightly read again from before it, once
            if turn and "\ufffd" in h[-2]["content"]:
                broken.append((h is hs[1], turn, r[-1]))
                r[-1] = 0
            h += [{"role": "assistant", "content": d["choices"][0]["message"]["content"]},
                  {"role": "user", "content": "Go on." if turn % 2 else "Tell me something about my name."}]
    # what a turn adds: the end of the answer, the new message, the start of the reply
    check("short conversations stay in their slots: each turn reads only what is new", all(x < 40 for r in read for x in r[1:]),
          f"read per turn {read}" + (f"; after half a character (conversation, turn, tokens read): {broken}" if broken else ""))


if not A.save and not A.check:
    stays()
    exact()
secrets()
print("FAILED" if FAILS else "all passed")
raise SystemExit(1 if FAILS else 0)
