#!/usr/bin/env python3
"""Conversations that write and read at the same time on one card: the speed of each, and of all together.

  mixes.py URL MODEL OUT.json write  [--n 1,2,3,4] [--depths 0,16000] [--tokens 700]
      n conversations, each past its prompt, write; measured while all of them write. Next to each: the same conversation
      alone, over the same tokens.
  mixes.py URL MODEL OUT.json mix --readers R --writers W [--size 60000] [--depth 16000] [--window 60]
      W conversations write while R fresh prompts of SIZE tokens, sent together, are read; measured while all of them are at it.
  mixes.py URL MODEL OUT.json wait --long N [--size 60000] [--short 1000]
      N long prompts together and, 5 s later, a short one (--short 0: none): the time to first token of each.

The speeds are counted at the client: a writer's from the text it received in the window (as tokens), a reader's from the
progress the server reports (return_progress).
"""
import argparse
import bisect
import http.client
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
TASKS = [
    "Write a complete Python module for a bank account simulation: accounts, transfers, interest, statements, a command line and "
    "thorough unit tests. Write all the code, at least 800 lines.",
    "Write a long story about a lighthouse keeper who finds a letter in a bottle every morning. At least 12 chapters of 500 words each.",
    "Write a complete JSON parser and serializer in C with error positions, Unicode escapes and a test program. At least 900 lines.",
    "Write a detailed history of bridges, from the first wooden ones to cable-stayed ones, in at least 15 sections of 300 words each.",
]
DOC = None


def text(chars, tag):
    """About `chars` characters of the repository's texts and sources, from a random place, unlike any other prompt from its first line on."""
    global DOC
    if DOC is None:
        parts = []
        for d, _, fs in sorted(os.walk(os.path.join(HERE, ".."))):
            if any(x in d for x in ("build", "third_party", ".git", "results", "draft-corpus", "data")):
                continue
            for f in sorted(fs):
                if f.endswith((".py", ".cu", ".cpp", ".h", ".cuh", ".md", ".js")):
                    with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                        parts.append(f"\n\n=== {f}\n" + fh.read())
        DOC = "".join(parts)
    a = random.randrange(max(1, len(DOC) - chars))
    return f"[document {tag} {random.random()}]\n" + DOC[a:a + chars]


class Req(threading.Thread):
    def __init__(self, url, prompt, max_tokens, progress=False):
        super().__init__(daemon=True)
        self.u = urllib.parse.urlparse(url)
        self.body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "stream": True,
                     "reasoning_effort": "off", "return_progress": progress}
        self.parts, self.at, self.prog = [], [], []
        self.final = self.error = self.sock = None
        self.t0 = self.t1 = None
        self.total = 0

    def run(self):
        try:
            c = http.client.HTTPConnection(self.u.hostname, self.u.port, timeout=3600)
            c.connect()
            self.sock = c.sock
            self.t0 = time.time()
            c.request("POST", "/v1/chat/completions", json.dumps(self.body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(r.read().decode())
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                now = time.time()
                d = json.loads(line[6:])
                if "error" in d:
                    raise RuntimeError(str(d["error"]))
                if d.get("prompt_progress"):
                    self.prog.append((now, d["prompt_progress"]["processed"]))
                    self.total = d["prompt_progress"].get("total") or 0
                if d.get("timings"):
                    self.final = d
                for ch in d.get("choices") or []:
                    t = ch.get("delta", {}).get("content")
                    if t:
                        self.parts.append(t)
                        self.at.append(now)
        except Exception as e:  # noqa: BLE001
            self.error = None if self.sock is None or self.t1 else repr(e)
        self.t1 = self.t1 or time.time()

    def drop(self):
        self.t1 = time.time()
        try:
            self.sock.shutdown(2)
        except (OSError, AttributeError):
            pass

    def first(self):
        return self.at[0] if self.at else None

    def until_first(self, limit=3600):
        while not self.at and self.is_alive() and time.time() - self.t_made < limit:
            time.sleep(0.01)

    def start(self):
        self.t_made = time.time()
        super().start()


class Counter:
    def __init__(self, model):
        import neo_server
        self.tk = neo_server.build_tokenizer(neo_server.read_gguf_kv(model))[0]

    def n(self, s):
        return len(self.tk.encode(s, add_special_tokens=False).ids)

    def writer(self, r, a, b):
        """Tokens/s between the first and the last piece in [a, b], the pauses in it, and the characters [c0, c1) it spans."""
        i, j = bisect.bisect_left(r.at, a), bisect.bisect_right(r.at, b) - 1
        if j - i < 3:
            return None
        c0 = sum(len(x) for x in r.parts[:i + 1])
        mid = "".join(r.parts[i + 1:j + 1])
        gaps = [y - x for x, y in zip(r.at[i:j], r.at[i + 1:j + 1])]
        return {"tok_s": self.n(mid) / (r.at[j] - r.at[i]), "pause_median_ms": statistics.median(gaps) * 1e3, "pause_longest_ms": max(gaps) * 1e3, "pause_p95_ms": sorted(gaps)[int(len(gaps) * 0.95)] * 1e3,
                "long_pauses": [[round(x - a, 2), round((y - x) * 1e3)] for x, y in zip(r.at[i:j], r.at[i + 1:j + 1]) if y - x > 0.15][:200],
                "span": (c0, c0 + len(mid)), "from_token": self.n("".join(r.parts[:i + 1]))}

    def alone(self, r, span):
        """r ran alone with the same text: its speed over the same characters."""
        at, k, i, j = [], 0, None, None
        for q, x in enumerate(r.parts):
            k += len(x)
            if i is None and k >= span[0]:
                i = q
            if k <= span[1]:
                j = q
        full = "".join(r.parts)
        if i is None or j is None or j - i < 3:
            return None
        c0 = sum(len(x) for x in r.parts[:i + 1])
        c1 = sum(len(x) for x in r.parts[:j + 1])
        return self.n(full[c0:c1]) / (r.at[j] - r.at[i])


def prompts(depth):
    random.seed(5)  # the same prompts in every run of this script
    p = [(text(int(depth * 3.05), q) + "\n\nIgnore the document above. " if depth else "") + TASKS[q] for q in range(4)]
    random.seed()
    return p


def warm(url, ps):
    """Each prompt read once, so that its conversation goes on from its snapshot."""
    n = []
    for p in ps:
        r = Req(url, p, 2)
        r.start()
        r.join()
        if r.error:
            raise SystemExit(r.error)
        n.append(r.final["usage"]["prompt_tokens"])
    return n


def show(x, f="{:.1f}"):
    return "-" if x is None else f.format(x)


def case_write(a, C):
    out = []
    for depth in (int(x) for x in a.depths.split(",")):
        ps = prompts(depth)
        ns = [int(x) for x in a.n.split(",")]
        at = warm(a.url, ps[:max(ns)])
        lone = []
        for p in ps[:max(ns)]:
            r = Req(a.url, p, a.tokens)
            r.start()
            r.join()
            lone.append(r)
        for n in ns:
            if n == 1:
                w = C.writer(lone[0], lone[0].at[0] + 0.3, lone[0].at[-1])
                out.append({"depth": at[0], "n": 1, "each": [w["tok_s"]], "total": w["tok_s"], "pause_longest_ms": w["pause_longest_ms"]})
                print(f"depth {at[0]}: 1 writes: {w['tok_s']:.1f} tok/s", flush=True)
                continue
            rs = [Req(a.url, p, a.tokens) for p in ps[:n]]
            for r in rs:
                r.start()
            for r in rs:
                r.join()
            lo, hi = max(r.first() for r in rs) + 0.3, min(r.at[-1] for r in rs)
            ws = [C.writer(r, lo, hi) for r in rs]
            if any(w is None for w in ws):  # they never all wrote at once (a server that serves one at a time)
                span = max(r.at[-1] for r in rs) - min(r.t0 for r in rs)
                tot = sum(C.n("".join(r.parts)) for r in rs) / span
                out.append({"depth": at[:n], "n": n, "queue_total": tot, "first_token_s": [r.first() - r.t0 for r in rs]})
                print(f"depth {at[:n]}: {n} wait for each other: all {tot:.1f} tok/s from the first request to the last token; first token after "
                      + ", ".join(f"{r.first() - r.t0:.1f}" for r in rs) + " s", flush=True)
                continue
            al = [C.alone(s, w["span"]) for s, w in zip(lone, ws)]
            same = ["".join(s.parts) == "".join(r.parts) for s, r in zip(lone, rs)]
            out.append({"depth": at[:n], "n": n, "window_s": hi - lo, "each": [w["tok_s"] for w in ws], "alone": al, "total": sum(w["tok_s"] for w in ws),
                        "pause_longest_ms": max(w["pause_longest_ms"] for w in ws), "same_text": same})
            print(f"depth {at[:n]}: {n} write for {hi - lo:.1f} s: " + ", ".join(f"{w['tok_s']:.1f} (alone {show(x)})" for w, x in zip(ws, al)) +
                  f" | all {sum(w['tok_s'] for w in ws):.1f} | longest pause {max(w['pause_longest_ms'] for w in ws):.0f} ms | same text as alone: {all(same)}", flush=True)
    return out


def case_mix(a, C):
    ps = prompts(a.depth)[:a.writers]
    at = warm(a.url, ps) if ps else []
    ws = [Req(a.url, p, 20000) for p in ps]
    for w in ws:
        w.start()
    for w in ws:
        w.until_first()
    if ws:
        time.sleep(4)
    rs = [Req(a.url, text(int(a.size * 3.05), f"r{i}") + "\n\nSummarise it in one sentence.", 4, progress=True) for i in range(a.readers)]
    for r in rs:
        r.start()
    t0 = time.time()
    if a.readers == 1 and not ws:  # alone: the server's own figure for the whole prompt
        rs[0].join()
        x = rs[0].final["timings"]
        print(f"1 reads alone: {x['prompt_per_second']:.0f} tok/s ({x['prompt_n']} tokens in {x['prompt_ms'] / 1e3:.1f} s)", flush=True)
        return {"readers": 1, "writers": 0, "read_total": x["prompt_per_second"], "prompt_n": x["prompt_n"], "read_tok_s": [x["prompt_per_second"]]}
    if a.readers > 1:
        return several(a, C, ps, at, ws, rs, t0)
    # the window: from the moment the reader has read a part, to its end or --window seconds
    while any(not [1 for _, n in r.prog if n > 0] for r in rs) and time.time() - t0 < 600:
        time.sleep(0.05)
    lo = time.time()
    while time.time() - lo < a.window and not any(r.at or not r.is_alive() for r in rs) and all(w.is_alive() for w in ws):
        time.sleep(0.05)
    hi = time.time()
    ended = not all(w.is_alive() for w in ws)
    for x in rs + ws:
        x.drop()
    for x in rs + ws:
        x.join(60)

    def rate(r):
        """Progress is reported after each chunk: from the first report in the window to the last one that moved."""
        v = [(t, n) for t, n in r.prog if n > 0 and lo - 1.5 <= t <= hi]
        v = [x for i, x in enumerate(v) if i == 0 or x[1] > v[i - 1][1]]
        return (v[-1][1] - v[0][1]) / (v[-1][0] - v[0][0]) if len(v) > 1 else None
    rr = [rate(r) for r in rs]
    ww = [C.writer(w, lo, hi) for w in ws]
    out = {"readers": a.readers, "writers": a.writers, "size": a.size, "depth": at, "window_s": hi - lo, "read_tok_s": rr,
           "read_total": sum(x or 0 for x in rr), "write": ww, "write_total": sum(w["tok_s"] for w in ww if w), "a_writer_ended": ended,
           "errors": [x.error for x in rs + ws if x.error]}
    print(f"{a.readers} read + {a.writers} write, {hi - lo:.0f} s: read " + ", ".join(show(x, "{:.0f}") for x in rr) + f" = {out['read_total']:.0f} tok/s"
          + ("; write " + ", ".join(show(w and w["tok_s"]) for w in ww) + f" = {out['write_total']:.1f} tok/s; pauses: median "
             + ", ".join(show(w and w["pause_median_ms"], "{:.0f}") for w in ww) + " ms, longest " + show(max([w["pause_longest_ms"] for w in ww if w] or [0]), "{:.0f}")
             + f" ms (writers at {at} + {[w and w['from_token'] for w in ww]} tokens)" if ws else "")
          + (" A WRITER ENDED" if ended else "") + (f" ERRORS {out['errors']}" if out["errors"] else ""), flush=True)
    return out


def several(a, C, ps, at, ws, rs, t0):
    """Several prompts: the server may read them one after the other (prompt_order), so what counts is all that is read together, from the first
    part that is read to --window seconds later, or until all are read or a writer ends."""
    while not any(n > 0 for r in rs for _, n in r.prog) and time.time() - t0 < 600:
        time.sleep(0.05)
    lo = time.time()
    while time.time() - lo < a.window and not all(r.at or not r.is_alive() for r in rs) and all(w.is_alive() for w in ws):
        time.sleep(0.05)
    hi = max((r.at[0] for r in rs), default=time.time()) if all(r.at for r in rs) else time.time()
    ended = not all(w.is_alive() for w in ws)
    for x in rs + ws:
        x.drop()
    for x in rs + ws:
        x.join(60)
    ev = []  # (when, tokens that one prompt went on by)
    for r in rs:
        v, was = sorted(set(r.prog + ([(r.at[0], r.total)] if r.at and r.total else []))), 0
        for t, n in v:
            if n > was:
                ev.append((t, n - was))
                was = n
    ev = sorted(x for x in ev if x[0] <= hi)
    total = sum(n for _, n in ev[1:]) / (ev[-1][0] - ev[0][0]) if len(ev) > 1 else 0
    ww = [C.writer(w, lo, hi) for w in ws]
    out = {"readers": a.readers, "writers": a.writers, "size": a.size, "depth": at, "window_s": hi - lo, "read_total": total, "write": ww,
           "write_total": sum(w["tok_s"] for w in ww if w), "a_writer_ended": ended, "errors": [x.error for x in rs + ws if x.error]}
    print(f"{a.readers} read + {a.writers} write, {hi - lo:.0f} s: read {total:.0f} tok/s together" + ("; write " + ", ".join(show(w and w["tok_s"]) for w in ww)
          + f" = {out['write_total']:.1f} tok/s" if ws else "") + (" A WRITER ENDED" if ended else "") + (f" ERRORS {out['errors']}" if out["errors"] else ""), flush=True)
    return out


def case_wait(a, C):
    rs = [Req(a.url, text(int(a.size * 3.05), f"l{i}") + "\n\nSummarise it in one sentence.", 4) for i in range(a.long)]
    for r in rs:
        r.start()
        time.sleep(0.15)  # in a known order
    if a.short:
        time.sleep(5)
        s = Req(a.url, text(int(a.short * 3.05), "s") + "\n\nSummarise it in one sentence.", 4)
        s.start()
        rs.append(s)
    for r in rs:
        r.join()
    tt = [r.first() - r.t0 if r.at else None for r in rs]
    n = [r.final["usage"]["prompt_tokens"] if r.final else None for r in rs]
    print(f"{a.long} long{' and a short' if a.short else ''}: first token after " + ", ".join(f"{show(t)} s ({k})" for t, k in zip(tt, n)), flush=True)
    return {"long": a.long, "short": a.short, "prompt_tokens": n, "first_token_s": tt, "errors": [r.error for r in rs if r.error]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("case", choices=["write", "mix", "wait"])
    ap.add_argument("--n", default="1,2,3,4")
    ap.add_argument("--depths", default="0,16000")
    ap.add_argument("--tokens", type=int, default=700)
    ap.add_argument("--readers", type=int, default=1)
    ap.add_argument("--writers", type=int, default=1)
    ap.add_argument("--size", type=int, default=60000)
    ap.add_argument("--depth", type=int, default=16000)
    ap.add_argument("--window", type=float, default=60)
    ap.add_argument("--long", type=int, default=1)
    ap.add_argument("--short", type=int, default=1000)
    a = ap.parse_args()
    C = Counter(a.model)
    r = {"write": case_write, "mix": case_mix, "wait": case_wait}[a.case](a, C)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "result": r}, f, indent=1)


if __name__ == "__main__":
    main()
