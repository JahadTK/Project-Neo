#!/usr/bin/env python3
"""Several conversations at once on one server: how fast is each, and all of them, and what does a prompt do to the writers?

  slots.py URL OUT.json --case write --n 1,2,3,4 [--depth 0|chars] [--tokens 400]
      n conversations start together and write TOKENS tokens each (greedy, no early end): tokens/s in total and of each,
      time to first token. A server that serves one at a time makes the others wait; the total counts from the start of the first
      to the end of the last.
  slots.py URL OUT.json --case prompt --prompts 4000,16000,60000 [--writers 1]
      WRITERS conversations write; a prompt of each size (tokens, roughly) arrives. The longest pause between two tokens of a writer,
      its speed before and during the read, and how long the prompt took.
"""
import argparse
import http.client
import json
import os
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [
    "Write a Python module with a small LRU cache class, a decorator that uses it, and unit tests for both.",
    "Explain how a suspension bridge carries its load, from the deck to the ground, for a curious teenager.",
    "Write a C function that parses an ISO 8601 date and time with a UTC offset, and explain each step.",
    "Write a short story about a lighthouse keeper who finds a letter in a bottle every morning.",
]


def text(chars, k):
    """About `chars` characters of plain English and code that differ from one k to the next (from the texts next to this file)."""
    d = os.path.join(HERE, "texts")
    t = ""
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                t += fh.read() + "\n\n"
    while len(t) < 2 * chars + 200000:
        t += f"\n\n--- part {len(t)} ---\n\n" + t
    a = (k * 77777) % max(1, len(t) - chars)
    return f"[document {k}]\n" + t[a:a + chars]


class Run(threading.Thread):
    """One streamed request; arrivals: [(time, tokens)]."""

    def __init__(self, url, prompt, tokens, seed=0, temp=0):
        super().__init__(daemon=True)
        self.u = urllib.parse.urlparse(url)
        self.body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": temp, "seed": seed,
                     "stream": True, "ignore_eos": True, "reasoning_effort": "off", "loop_guard": "off", "return_token_ids": True}
        self.at = []
        self.final = None
        self.error = None

    def run(self):
        try:
            self.t0 = time.time()
            c = self.conn = http.client.HTTPConnection(self.u.hostname, self.u.port, timeout=1800)
            c.connect()
            self.sock = c.sock
            c.request("POST", "/v1/chat/completions", json.dumps(self.body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(r.read().decode())
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                d = json.loads(line[6:])
                if "error" in d:
                    raise RuntimeError(d["error"])
                if d.get("timings"):
                    self.final = d
                ch = d["choices"][0] if d.get("choices") else None
                if ch and (ch["delta"].get("content") or ch["delta"].get("reasoning_content")):
                    self.at.append(time.time())
            self.t1 = time.time()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)
            self.t1 = time.time()

    def row(self):
        t = (self.final or {}).get("timings") or {}
        gaps = [b - a for a, b in zip(self.at, self.at[1:])]
        return {"ttft_s": round(self.at[0] - self.t0, 3) if self.at else None, "tokens": t.get("predicted_n"),
                "tok_s": round(t.get("predicted_per_second", 0), 2), "prompt_n": t.get("prompt_n"),
                "read_s": round(t.get("prompt_ms", 0) / 1e3, 2), "longest_gap_s": round(max(gaps), 3) if gaps else None,
                "steps": t.get("steps"), "drafted": t.get("draft_n"), "accepted": t.get("draft_n_accepted"), "error": self.error,
                "ids": (self.final or {}).get("token_ids")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--case", choices=["write", "prompt"], default="write")
    ap.add_argument("--n", default="1,2,3,4")
    ap.add_argument("--depth", type=int, default=0, help="characters of text before each question (54000: about 15K tokens)")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--prompts", default="4000,16000,60000")
    ap.add_argument("--writers", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0)
    a = ap.parse_args()
    out = {"case": a.case, "runs": []}
    k = int(time.time()) % 1000 if a.case == "prompt" else 1
    # warm: the prompts are read once, so that the writing is measured, not the reading (they continue from their parked state)
    Run(a.url, "Say hello.", 8).run()
    if a.case == "write":
        prompts = [(text(a.depth, q + 1) + "\n\n" if a.depth else "") + TASKS[q] for q in range(4)]
        ns = [int(x) for x in a.n.split(",")]
        if a.depth:
            for q in range(max(ns)):
                Run(a.url, prompts[q], 4).run()
        for n in ns:
            rs = [Run(a.url, prompts[q], a.tokens, seed=q, temp=a.temp) for q in range(n)]
            for r in rs:
                r.start()
            for r in rs:
                r.join()
            rows = [r.row() for r in rs]
            span = max(r.t1 for r in rs) - min(r.t0 for r in rs)
            tot = sum(x["tokens"] or 0 for x in rows) / span
            out["runs"].append({"n": n, "total_tok_s": round(tot, 2), "span_s": round(span, 2), "each": rows})
            print(f"n={n}: total {tot:.1f} tok/s in {span:.1f} s; each " + ", ".join(f"{x['tok_s']:.1f}" for x in rows) +
                  "; first token " + ", ".join(f"{x['ttft_s']}" for x in rows) + " s; longest gap " +
                  ", ".join(f"{x['longest_gap_s']}" for x in rows) + "".join(f" ERROR {x['error']}" for x in rows if x["error"]), flush=True)
    else:
        for size in (int(x) for x in a.prompts.split(",")):
            k += 1
            ws = [Run(a.url, TASKS[q], 6000, seed=q) for q in range(a.writers)]
            for w in ws:
                w.start()
            time.sleep(6)
            p = Run(a.url, text(int(size * 3.6), k) + "\n\nSummarise the document in one sentence.", 16)
            ta = time.time()
            p.start()
            p.join()
            tb = p.at[0] if p.at else time.time()
            rows = []
            for w in ws:
                at = list(w.at)
                before = [x for x in at if ta - 5 <= x < ta]
                during = [x for x in at if ta <= x <= tb]
                edge = [x for x in at if x < ta][-1:] + during + [x for x in at if x > tb][:1]
                gaps = sorted(b - a_ for a_, b in zip(edge, edge[1:]))
                rows.append({"chunks_s_before": round(len(before) / 5, 2), "chunks_s_during": round(len(during) / max(tb - ta, 1e-3), 2),
                             "longest_pause_s": round(gaps[-1], 3) if gaps else None, "p95_pause_s": round(gaps[int(len(gaps) * .95)], 3) if gaps else None,
                             "error": w.error})
            x = p.row()
            out["runs"].append({"size": size, "prompt_tokens": x["prompt_n"], "first_token_s": x["ttft_s"], "writers": rows, "error": x["error"]})
            print(f"prompt of {x['prompt_n']} tokens: first token after {x['ttft_s']} s ({(x['prompt_n'] or 0) / max(x['ttft_s'] or 1e9, 1e-3):.0f} tok/s); writers' steps/s "
                  + ", ".join(f"{w['chunks_s_before']} -> {w['chunks_s_during']} (longest pause {w['longest_pause_s']} s, p95 {w['p95_pause_s']})" for w in rows)
                  + (f" ERROR {x['error']}" if x["error"] else ""), flush=True)
            for w in ws:  # gone: their clients close
                w.final = None
            drop(ws)
            time.sleep(3)
    json.dump(out, open(a.out, "w"), indent=1)


def drop(ws):
    """The writers are cut off by asking for no more: their connections are dropped with their sockets."""
    for w in ws:
        try:
            w.sock.shutdown(2)
        except (OSError, AttributeError):
            pass
    for w in ws:
        w.join(60)


if __name__ == "__main__":
    main()
