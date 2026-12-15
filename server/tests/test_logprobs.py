"""logprobs and top_logprobs against a running server, OpenAI style. Standard library only.

    python3 server/tests/test_logprobs.py http://127.0.0.1:8094 [API_KEY]

The values themselves are checked against the logits by engine/tests/test_logprobs.cu; this checks the API: the shape,
that the tokens spell the text, greedy answers choose the top token, streamed entries equal the whole answer's, the text
is the same with logprobs on and off, and bad values are refused.
"""
import http.client
import json
import math
import sys
from urllib.parse import urlparse

U = urlparse(sys.argv[1])
KEY = sys.argv[2] if len(sys.argv) > 2 else ""
HEAD = {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}
bad = 0


def ok(cond, name, detail=""):
    global bad
    bad += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"   {detail}" if detail != "" else ""), flush=True)


def post(path, body):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=900)
    c.request("POST", path, json.dumps(body), HEAD)
    r = c.getresponse()
    if not body.get("stream") or r.status != 200:
        b = r.read()
        c.close()
        return r.status, json.loads(b) if b else {}
    out = []
    for ln in r:
        if ln.startswith(b"data: ") and ln.strip() != b"data: [DONE]":
            out.append(json.loads(ln[6:]))
    c.close()
    return r.status, out


def spelled(entries):
    return bytes(b for e in entries for b in e["bytes"]).decode("utf-8", "replace")


def check_entries(entries, k, greedy, name):
    good = all(e["logprob"] <= 1e-6 and len(e["top_logprobs"]) == k for e in entries)
    ok(good, f"{name}: every entry has a logprob <= 0 and {k} top tokens")
    if k:
        order = all(all(a["logprob"] >= b["logprob"] for a, b in zip(e["top_logprobs"], e["top_logprobs"][1:])) for e in entries)
        ok(order, f"{name}: top tokens most likely first")
        mass = max(sum(math.exp(t["logprob"]) for t in e["top_logprobs"]) for e in entries)
        ok(mass <= 1.0 + 1e-4, f"{name}: the top tokens' probabilities add up to at most 1", f"max {mass:.6f}")
        inside = all(e["logprob"] <= e["top_logprobs"][0]["logprob"] + 1e-6 for e in entries)
        ok(inside, f"{name}: no token is more likely than the top one")
        if greedy:
            top1 = all(e["token"] == e["top_logprobs"][0]["token"] and abs(e["logprob"] - e["top_logprobs"][0]["logprob"]) < 1e-6
                       for e in entries)
            ok(top1, f"{name}: greedy chooses the top token every time")


def main():
    msg = [{"role": "user", "content": "Name three rivers in Europe, one line each."}]
    base = dict(messages=msg, max_tokens=120, temperature=0, reasoning_effort="off")
    s, plain = post("/v1/chat/completions", base)
    ok(s == 200 and "logprobs" not in plain["choices"][0], "without logprobs: no logprobs in the answer")
    s, r = post("/v1/chat/completions", dict(base, logprobs=True, top_logprobs=5))
    ok(s == 200, "chat with logprobs", s)
    ch = r["choices"][0]
    content = ch["message"]["content"]
    lp = ch["logprobs"]["content"]
    ok(content == plain["choices"][0]["message"]["content"], "the text is the same with logprobs on and off")
    ok(spelled(lp) == content, "the tokens spell the content", f"{len(lp)} tokens")
    ok(len(lp) == r["usage"]["completion_tokens"], "one entry per token written", f"{len(lp)} / {r['usage']['completion_tokens']}")
    check_entries(lp, 5, True, "chat")
    # streamed: the same entries, spread over the chunks
    s, chunks = post("/v1/chat/completions", dict(base, logprobs=True, top_logprobs=5, stream=True))
    got = [e for c in chunks for x in c.get("choices", []) for e in ((x.get("logprobs") or {}).get("content") or [])]
    ok([(e["token"], round(e["logprob"], 5)) for e in got] == [(e["token"], round(e["logprob"], 5)) for e in lp],
       "streamed entries equal the whole answer's", f"{len(got)} / {len(lp)}")
    # sampled: the drawn token need not be the top one, but it is among the probabilities reported
    s, r = post("/v1/chat/completions", dict(base, logprobs=True, top_logprobs=20, temperature=1.0, seed=11))
    lp2 = r["choices"][0]["logprobs"]["content"]
    check_entries(lp2, 20, False, "sampled")
    ok(spelled(lp2) == r["choices"][0]["message"]["content"], "sampled: the tokens spell the content")
    # logprobs without top tokens
    s, r = post("/v1/chat/completions", dict(base, logprobs=True))
    ok(s == 200 and all(e["top_logprobs"] == [] for e in r["choices"][0]["logprobs"]["content"]), "logprobs: true alone: no top tokens")
    # reasoning: its tokens apart from the answer's
    s, r = post("/v1/chat/completions", dict(base, logprobs=True, top_logprobs=2, reasoning_effort="low", max_tokens=600))
    ch = r["choices"][0]
    rl = ch["logprobs"].get("reasoning_content") or []
    ok(s == 200 and rl and spelled(rl).strip() == (ch["message"].get("reasoning_content") or "").strip(),
       "reasoning: its tokens spell the reasoning", f"{len(rl)} tokens")
    if ch["message"].get("content"):
        ok(spelled(ch["logprobs"]["content"]).strip() == ch["message"]["content"].strip(), "reasoning: the answer's tokens spell the answer")
    # completions: the legacy format
    s, r = post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0, "logprobs": 3})
    c = r["choices"][0]
    lpc = c.get("logprobs") or {}
    ok(s == 200 and len(lpc.get("tokens", [])) == len(lpc.get("token_logprobs", [])) == len(lpc.get("top_logprobs", [])) > 0,
       "completions: tokens, token_logprobs and top_logprobs line up")
    ok("".join(lpc["tokens"]) == c["text"], "completions: the tokens spell the text")
    ok(all(len(t) <= 3 for t in lpc["top_logprobs"]) and lpc["text_offset"][0] == 0, "completions: top_logprobs objects, offsets from 0")
    s, chunks = post("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 12, "temperature": 0, "logprobs": 3,
                                         "stream": True})
    st = [t for ch in chunks for x in ch.get("choices", []) for t in ((x.get("logprobs") or {}).get("tokens") or [])]
    ok(st == lpc["tokens"], "completions streamed: the same tokens")
    # refused
    for body, what in ((dict(base, logprobs=True, top_logprobs=21), "top_logprobs 21"),
                       (dict(base, top_logprobs=3), "top_logprobs without logprobs"),
                       (dict(base, logprobs="yes"), "logprobs not a boolean")):
        s, r = post("/v1/chat/completions", body)
        ok(s == 400 and "logprobs" in r["error"]["message"], f"refused: {what}", r.get("error", {}).get("message"))
    s, r = post("/v1/completions", {"prompt": "x", "max_tokens": 2, "logprobs": 99})
    ok(s == 400, "refused: completions logprobs 99")
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(1 if bad else 0)


main()
