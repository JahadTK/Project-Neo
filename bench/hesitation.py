#!/usr/bin/env python3
"""hesitation.py: hesitation-rate comparison for Project Neo (watch condition for the half2 prompt GEMM).

  hesitation.py run URL OUT.jsonl [--prompts bench/hesitation_prompts.json] [--think-max 8192] [--plain-max 2500]
      [--ids c05,c07] [--temp 0] [--seed 1]
      Sends every prompt (greedy, fixed seed) to an OpenAI-compatible server (Neo's solo_server.py or llama.cpp's
      llama-server, bench/llama_ref.sh) and appends one JSON line per answer. Resumes: ids already in OUT are skipped.
  hesitation.py report LABEL=OUT.jsonl [LABEL=OUT.jsonl ...] [--pair A,B ...] [--boot 10000]
      Counts hesitation markers per 1,000 generated tokens (reasoning + answer text, fenced code blocks excluded from
      the matching but not from the token count) and prints a markdown table with bootstrap 95% intervals over
      prompts, split by reasoning on/off, plus paired per-prompt differences.

Markers (case-insensitive, word boundaries): Hmm, Wait, Actually, "that's not right/correct" (and "that's wrong",
"isn't right"), restart phrases (let me redo / start over / recompute / recheck / reconsider / try again / scratch
that / on second thought / I made a mistake ...). Prompts are original (not from bench.py or GPQA)."""
import json
import os
import random
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

MARKERS = {
    "hmm": re.compile(r"\bhm+\b", re.I),
    "wait": re.compile(r"\bwait\b", re.I),
    "actually": re.compile(r"\bactually\b", re.I),
    "not_right": re.compile(
        r"\b(?:that|this|it)(?:'s|’s| is| was)(?: not|n't) (?:right|correct|quite right)\b"
        r"|\b(?:that|this)(?:'s|’s| is) wrong\b"
        r"|\b(?:isn't|isn’t|wasn't|wasn’t) (?:right|correct)\b", re.I),
    "restart": re.compile(
        r"\blet me (?:re-?do|re-?start|start over|re-?compute|re-?calculate|re-?check|re-?consider|re-?think|"
        r"re-?examine|re-?evaluate|re-?count|re-?verify|re-?read|try again|correct (?:that|this|myself))\b"
        r"|\bstart(?:ing)? over\b|\bscratch that\b|\bon second thought\b"
        r"|\bI made (?:a|an) (?:mistake|error)\b|\bI (?:was|am) wrong\b|\bmy mistake\b", re.I),
}
FENCE = re.compile(r"```.*?(?:```|$)", re.S)


def post(url, body, timeout=7200):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(argv):
    url, out = argv[0], argv[1]
    opts = dict(zip(argv[2::2], argv[3::2]))
    prompts = json.load(open(opts.get("--prompts", os.path.join(HERE, "hesitation_prompts.json"))))
    think_max, plain_max = int(opts.get("--think-max", 8192)), int(opts.get("--plain-max", 2500))
    if "--ids" in opts:
        keep = set(opts["--ids"].split(","))
        prompts = [p for p in prompts if p["id"] in keep]
    temp = float(opts.get("--temp", 0))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out) if l.strip()}
    for p in prompts:
        if p["id"] in done:
            continue
        effort = "xhigh" if p["think"] else "off"
        body = {"model": "x", "messages": [{"role": "user", "content": p["prompt"]}],
                "max_tokens": think_max if p["think"] else plain_max, "temperature": temp, "top_k": 1 if temp == 0 else 0, "top_p": 1.0,
                "seed": int(opts.get("--seed", 1)),
                "reasoning_effort": "none" if not p["think"] else "xhigh",
                "chat_template_kwargs": {"reasoning_effort": effort, "enable_thinking": bool(p["think"])}}
        t = time.time()
        res = post(url, body)
        ch = res["choices"][0]
        msg = ch["message"]
        rec = {"id": p["id"], "cat": p["cat"], "think": p["think"], "n_gen": res["usage"]["completion_tokens"],
               "finish": ch.get("finish_reason"), "secs": round(time.time() - t, 1),
               "reasoning": msg.get("reasoning_content") or "", "content": msg.get("content") or "",
               "timings": res.get("timings", {}), "loop_stats": res.get("loop_stats")}
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{p['id']}: {rec['n_gen']} tokens, {rec['finish']}, {rec['secs']} s, "
              f"reasoning {len(rec['reasoning'])} chars", flush=True)


def counts(rec):
    text = FENCE.sub(" ", rec["reasoning"] + "\n" + rec["content"])
    return {k: len(r.findall(text)) for k, r in MARKERS.items()}


def load(path):
    recs = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            r["c"] = counts(r)
            r["hits"] = sum(r["c"].values())
            recs[r["id"]] = r
    return recs


def rate(rs, key=None):
    hits = sum((r["c"][key] if key else r["hits"]) for r in rs)
    toks = sum(r["n_gen"] for r in rs)
    return 1000.0 * hits / max(toks, 1)


def boot_ci(rs, nboot, key=None, seed=7):
    rng = random.Random(seed)
    v = sorted(rate([rng.choice(rs) for _ in rs], key) for _ in range(nboot))
    return v[int(0.025 * nboot)], v[int(0.975 * nboot) - 1]


def report(argv):
    sets, pairs, nboot = [], [], 10000
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--pair":
            pairs.append(argv[i + 1].split(",")); i += 2; continue
        if a == "--boot":
            nboot = int(argv[i + 1]); i += 2; continue
        lab, path = a.split("=", 1)
        sets.append((lab, load(path))); i += 1
    ids = sorted(set.intersection(*[set(r) for _, r in sets]))
    print(f"prompts common to all sets: {len(ids)}\n")
    for title, sel in (("all", lambda r: True), ("reasoning on", lambda r: r["think"]),
                       ("reasoning off", lambda r: not r["think"])):
        print(f"### {title}\n")
        print("| setup | prompts | tokens | truncated | per 1K tokens (95% CI) | median per prompt | " +
              " | ".join(MARKERS) + " |")
        print("| --- " * (6 + len(MARKERS)) + "|")
        for lab, recs in sets:
            rs = [recs[k] for k in ids if sel(recs[k])]
            if not rs:
                continue
            lo, hi = boot_ci(rs, nboot)
            per = sorted(1000.0 * r["hits"] / max(r["n_gen"], 1) for r in rs)
            med = per[len(per) // 2]
            trunc = sum(r["finish"] == "length" for r in rs)
            print(f"| {lab} | {len(rs)} | {sum(r['n_gen'] for r in rs)} | {trunc} | {rate(rs):.2f} ({lo:.2f}-{hi:.2f})"
                  f" | {med:.2f} | " + " | ".join(f"{rate(rs, k):.2f}" for k in MARKERS) + " |")
        print()
    rng = random.Random(11)
    for a, b in pairs:
        ra, rb = dict(sets)[a], dict(sets)[b]
        print(f"### paired: {a} minus {b} (per-prompt rate difference, bootstrap over prompts)\n")
        for title, sel in (("all", lambda r: True), ("reasoning on", lambda r: r["think"]),
                           ("reasoning off", lambda r: not r["think"])):
            ks = [k for k in ids if sel(ra[k])]
            if not ks:
                continue
            def diff(kk):
                return rate([ra[k] for k in kk]) - rate([rb[k] for k in kk])
            v = sorted(diff([rng.choice(ks) for _ in ks]) for _ in range(nboot))
            higher = sum(1000.0 * ra[k]["hits"] / ra[k]["n_gen"] > 1000.0 * rb[k]["hits"] / rb[k]["n_gen"]
                         for k in ks)
            lower = sum(1000.0 * ra[k]["hits"] / ra[k]["n_gen"] < 1000.0 * rb[k]["hits"] / rb[k]["n_gen"]
                        for k in ks)
            print(f"- {title}: {diff(ks):+.2f} per 1K (95% CI {v[int(0.025 * nboot)]:+.2f} to "
                  f"{v[int(0.975 * nboot) - 1]:+.2f}); {a} higher on {higher}, lower on {lower} of {len(ks)} prompts")
        print()
    print("### per prompt (hits / tokens)\n")
    print("| id | " + " | ".join(lab for lab, _ in sets) + " |")
    print("| --- " * (1 + len(sets)) + "|")
    for k in ids:
        print(f"| {k} | " + " | ".join(f"{r[k]['hits']} / {r[k]['n_gen']}" for _, r in sets) + " |")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](sys.argv[2:])
