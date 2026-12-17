#!/usr/bin/env python3
"""cards.py: decode rate on several cards at once, with prompt reading kept out of it.

    cards.py URL N OUT.json [--case fresh|long|read] [--bench-py PATH] [--model MODEL.gguf] [--rounds R]

N identical conversations are sent at the same moment, one per card (each with its own X-Conversation-Id, so the pool
gives each a card of its own), streamed. For every request the server's own timings give

  prompt reading rate   prompt tokens / time to the first token           (timings.prompt_per_second)
  decode rate           generated tokens / time spent generating them     (timings.predicted_per_second)

and the client notes when each one's first and last token arrived. The common decode window of a round runs from the
last first token to the first last token: every conversation is decoding in it, none is reading its prompt. Over it

  sum of decode rates   tokens generated inside the window, all conversations, / the window's length

counted from the streamed text with the model's tokenizer (--model; without it, each request's decode rate times the
window). Prompt time is never in either number. Wall time per round is reported separately, labelled as such.

Cases (greedy, so all N write the same text and the same number of tokens; with --defaults they sample, and differ):
  fresh  the 12 'fresh' prompts of upstream Scream-P100's bench/bench.py (--bench-py), 300 tokens each, reasoning low as
         bench.py has it, one round per prompt: the same test as the one-card figures in the README
  long   one long answer (an essay of about 2,000 words), reasoning off, up to 2,048 tokens, --rounds times
  read   prompt reading: one fresh prompt of about 60K tokens on every card at the same moment, --rounds times, another text
         each round. Each prompt's rate is the server's (its tokens / the time spent reading them). The common reading
         window runs from the moment the last card has begun to read to the moment the first one is done, so time in which
         only some cards read is not in it. The sum is the tokens all cards read inside it / its length; of a prompt that
         was read partly outside the window, the share of its reading time inside it counts
"""
import argparse
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.request

LONG = ("Write a detailed essay of about 2,000 words on the history of the printing press, from block printing in East "
        "Asia to Gutenberg and the spread of print in Europe, and what it changed for science, religion and politics. "
        "Use headings.")


def fresh_prompts(path):
    spec = importlib.util.spec_from_file_location("upstream_bench", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return list(m.FRESH)


SAMPLING = {"temperature": 0.0}  # --defaults: none, so the server's own (the model's: temperature 1.0, top-p 0.95, top-k 20)


def one(url, prompt, max_tokens, effort, cid, out, go):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **SAMPLING,
            "reasoning_effort": effort, "stream": True, "loop_guard": "off"}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Conversation-Id": cid})
    go.wait()
    r = {"sent": time.time(), "pieces": []}
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if "timings" in d:
                r["timings"], r["usage"] = d["timings"], d.get("usage")
            for c in d.get("choices") or []:
                t = (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content")
                if t:
                    r["pieces"].append((time.time(), t))
    r["end"] = time.time()
    out[cid] = r


def read_one(url, prompt, cid, out, go):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": 16, "temperature": 0.0,
            "reasoning_effort": "off", "stream": True, "loop_guard": "off"}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Conversation-Id": cid})
    go.wait()
    r = {"text": ""}
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if "timings" in d:
                r["timings"] = d["timings"]
            for c in d.get("choices") or []:
                t = (c.get("delta") or {}).get("content")
                if t and not r["text"]:
                    r["end"] = time.time()  # the first token: the prompt is read
                r["text"] += t or ""
    r["start"] = r["end"] - r["timings"]["prompt_ms"] / 1e3
    out[cid] = r


def read_round(url, n, prompt, tag):
    out, go = {}, threading.Barrier(n)
    th = [threading.Thread(target=read_one, args=(url, prompt, f"{tag}-{i}", out, go)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    rs = list(out.values())
    a, b = max(r["start"] for r in rs), min(r["end"] for r in rs)
    inside = sum(r["timings"]["prompt_n"] * (b - a) / (r["end"] - r["start"]) for r in rs)
    return {"read": [r["timings"]["prompt_per_second"] for r in rs], "prompt_n": [r["timings"]["prompt_n"] for r in rs],
            "window_s": b - a, "tokens_in_window": inside, "sum_read": inside / (b - a),
            "apart_s": [a - min(r["start"] for r in rs), max(r["end"] for r in rs) - b],
            "same_text": len({r["text"] for r in rs}) == 1, "text": rs[0]["text"]}


def read_case(a):
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "texts", "ctx-text.txt"), encoding="utf-8").read()
    chars = int(60000 * 3.37)
    rounds = []
    for i in range(a.rounds):
        o = i * chars % (len(text) - chars)
        r = read_round(a.url, a.n, text[o:o + chars] + "\n\nSay in one sentence what this is.", f"read{a.n}-{i}-{time.time():.0f}")
        rounds.append(r)
        print(f"round {i}: {r['prompt_n'][0]} tokens each, read {[round(x, 1) for x in r['read']]}, sum {r['sum_read']:.1f} tok/s over "
              f"{r['window_s']:.2f} s (starts {r['apart_s'][0]:.2f} s apart, ends {r['apart_s'][1]:.2f} s), "
              f"same text {r['same_text']}", flush=True)
    win = sum(r["window_s"] for r in rounds)
    summary = {"cards": a.n, "case": "read",
               "read_per_prompt": sum(sum(r["prompt_n"]) for r in rounds) / sum(n / x for r in rounds for n, x in zip(r["prompt_n"], r["read"])),
               "sum_read": sum(r["tokens_in_window"] for r in rounds) / win, "window_total_s": win,
               "all_same_text": all(r["same_text"] for r in rounds)}
    json.dump({"summary": summary, "rounds": rounds}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


def rnd(url, n, prompt, max_tokens, effort, tag, tok):
    out, go = {}, threading.Barrier(n)
    th = [threading.Thread(target=one, args=(url, prompt, max_tokens, effort, f"{tag}-{i}", out, go)) for i in range(n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    rs = list(out.values())
    first = max(r["pieces"][0][0] for r in rs)
    last = min(r["pieces"][-1][0] for r in rs)
    win = last - first
    per = []
    for r in rs:
        tm = r["timings"]
        per.append({"decode": tm["predicted_per_second"], "prompt_read": tm["prompt_per_second"], "prompt_n": tm["prompt_n"],
                    "gen": tm["predicted_n"], "ttft": r["pieces"][0][0] - r["sent"]})
    if tok and win > 0:
        inside = sum(len(tok.encode(t, add_special_tokens=False).ids) for r in rs for (a, t) in r["pieces"] if first < a <= last)
        summed = inside / win
    else:
        inside, summed = None, sum(p["decode"] for p in per)
    texts = {"".join(t for _, t in r["pieces"]) for r in rs}
    return {"per_request": per, "window_s": win, "tokens_in_window": inside, "sum_decode": summed,
            "sum_of_rates": sum(p["decode"] for p in per), "wall_s": wall, "same_text": len(texts) == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("n", type=int)
    ap.add_argument("out")
    ap.add_argument("--case", default="fresh", choices=["fresh", "long", "read"])
    ap.add_argument("--bench-py")
    ap.add_argument("--model", help="the GGUF, for its tokenizer (needs the server's Python packages)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--defaults", action="store_true", help="sample with the server's defaults instead of greedy (the texts then differ)")
    a = ap.parse_args()
    if a.defaults:
        SAMPLING.clear()
    if a.case == "read":
        return read_case(a)
    tok = None
    if a.model:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
        import neo_server as s
        tok = s.build_tokenizer(s.read_gguf_kv(a.model))[0]
    jobs = [(p, 300, "low") for p in fresh_prompts(a.bench_py)] if a.case == "fresh" else [(LONG, 2048, "none")] * a.rounds
    rounds = []
    for i, (p, m, e) in enumerate(jobs):
        r = rnd(a.url, a.n, p, m, e, f"{a.case}{a.n}-{i}-{time.time():.0f}", tok)
        rounds.append(r)
        print(f"round {i}: decode {[round(x['decode'], 1) for x in r['per_request']]}, sum {r['sum_decode']:.1f} tok/s over "
              f"{r['window_s']:.2f} s, wall {r['wall_s']:.2f} s, same text {r['same_text']}", flush=True)
    dec = [x["decode"] for r in rounds for x in r["per_request"]]
    gen = sum(x["gen"] for r in rounds for x in r["per_request"])
    dms = sum(x["gen"] / x["decode"] for r in rounds for x in r["per_request"] if x["decode"])
    win = sum(r["window_s"] for r in rounds)
    tin = sum(r["tokens_in_window"] or 0 for r in rounds)
    summary = {
        "cards": a.n, "case": a.case, "sampling": "defaults" if a.defaults else "greedy",
        "decode_per_request": gen / dms if dms else None,  # all generated tokens over all decode time, per request
        "decode_min": min(dec), "decode_max": max(dec),
        "sum_decode": tin / win if tok else sum(r["sum_decode"] * r["window_s"] for r in rounds) / win,
        "window_total_s": win,
        "prompt_read": sum(x["prompt_n"] for r in rounds for x in r["per_request"]) /
        sum(x["prompt_n"] / x["prompt_read"] for r in rounds for x in r["per_request"] if x["prompt_read"]),
        "wall_tokens_per_s": gen / sum(r["wall_s"] for r in rounds),  # end to end, prompt reading included: not a decode rate
        "all_same_text": all(r["same_text"] for r in rounds),
    }
    json.dump({"summary": summary, "rounds": rounds}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
