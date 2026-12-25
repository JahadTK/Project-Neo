#!/usr/bin/env python3
"""Every model on one card and on two as one, through the installed server (./neo): writing, reading, both at once with 1, 2 and 4
conversations, and one conversation that grows to 900K tokens. Nothing else may run on the computer meanwhile.

  matrix.py OUT_DIR [--setups ista:0,q4:0+1,...] [--parts one,two,four,long,deep] [--client "command for the fresh/edit/long test"]

Run it in the Project Neo folder. Each part writes its own JSON file; parts that are there already are skipped, so it can be started again.
The settings it needs are given with each ./neo load; load_at_start is not changed."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ALL = "q4:0+1,ista:0,iq2s:0,ista:0+1,iq2s:0+1,q4:0,swift:0,swift:0+1"
STEPS = (32_000, 128_000, 256_000, 512_000, 900_000)


def neo(*a):
    r = subprocess.run(["./neo", *a], capture_output=True, text=True, env=dict(os.environ, NEO_YES="1"))
    if r.returncode:
        raise RuntimeError(f"./neo {' '.join(a)}: {(r.stdout + r.stderr)[-400:]}")
    return r.stdout


def get(url, body=None, timeout=7200):
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def book():
    """Real text, long enough for 900K tokens without a repeat."""
    out = [open(os.path.join(HERE, "texts", "ctx-text.txt"), encoding="utf-8").read()]
    for top in ("/usr/lib/python3", "/usr/share/doc", "/usr/share/perl"):
        for d, _, fs in sorted(os.walk(top)):
            for f in sorted(fs):
                if f.endswith((".py", ".txt", ".pl", ".pm", ".md")) and sum(map(len, out)) < 6_000_000:
                    try:
                        out.append(open(os.path.join(d, f), encoding="utf-8").read())
                    except (OSError, UnicodeDecodeError):
                        pass
    return "\n".join(out)


def grow(url, name, steps):
    """One conversation's document grows: each request goes on where the last one ended. Reading speed of the new part, writing speed after it."""
    text, res = book(), []
    ask = lambda t, n: get(url + "/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": t}], "max_tokens": n, "temperature": 0, "ignore_eos": True,
                                                          "reasoning_effort": "off", "loop_guard": "off"})
    per = None  # characters a token
    for n in steps:
        k = int(n * (per or 3.2))
        for _ in range(4):  # its length in tokens, counted without reading it
            got = get(url + "/v1/messages/count_tokens", {"model": name, "messages": [{"role": "user", "content": text[:k]}]})["input_tokens"]
            if abs(got - n) < 0.01 * n:
                break
            k = int(k * n / got)
        per = k / got
        r = ask(text[:k] + "\n\nWhat is the text above about? Answer in detail.", 300)
        t = r["timings"]
        res.append({"depth": r["usage"]["prompt_tokens"], "read_n": t["prompt_n"], "read": t["prompt_per_second"], "write": t["predicted_per_second"]})
        print(f"    {res[-1]['depth']:>7} tokens: read {t['prompt_n']} at {t['prompt_per_second']:.0f}, wrote at {t['predicted_per_second']:.1f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--setups", default=ALL)
    ap.add_argument("--parts", default="one,two,four,long,deep")
    ap.add_argument("--client", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, "setup")
    from neolib import conf, proc
    w = proc.workers()[0]
    url = proc.url(w)
    lib = lambda m: next(x for x in get(url + "/neo/models")["models"] if x["key"] == m)
    limits = get(url + "/neo/models")["limits"]

    def loaded(m, cards, slots, context):
        x = lib(m)
        others = [y["key"] for y in get(url + "/neo/models")["models"] if y["state"] == "ready" and y["key"] != m]
        for o in others:
            neo("unload", o)
        if not (x["state"] == "ready" and x["cards"] == cards and x["slots"] == slots and x["context"] == context):
            if x["state"] == "ready":
                neo("unload", m)
            neo("load", m, cards, "--slots", str(slots), "--context", str(context))
        return lib(m)

    def part(tag, f):
        p = os.path.join(a.out, tag + ".json")
        if os.path.exists(p):
            return
        t0 = time.time()
        print(f"== {tag}  {time.strftime('%H:%M')}", flush=True)
        try:
            r = f()
        except Exception as e:  # noqa: BLE001 - the others are still wanted
            print(f"   FAILED: {type(e).__name__}: {e}", flush=True)
            return
        with open(p, "w", encoding="utf-8") as h:
            json.dump(dict(r, seconds=round(time.time() - t0)), h, indent=1)

    def mixes(m, *x):
        o = os.path.join(a.out, "tmp.json")
        r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "mixes.py"), url, lib(m)["path"] if "path" in lib(m) else conf.load(quiet=True)[f"{m}.model"], o, *map(str, x)],
                           capture_output=True, text=True, timeout=5400)
        print("    " + (r.stdout.strip() or r.stderr[-300:]).replace("\n", "\n    "), flush=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-300:])
        return json.load(open(o, encoding="utf-8"))["result"]

    def client(k):
        o = subprocess.run(f"{a.client} --url {url} --out {a.out}/tmp-client.json", shell=True, capture_output=True, text=True, timeout=3600).stdout
        v = {k: float(x) for k, x in re.findall(r"^(fresh|edit py|edit md|long read|long, write)\s+([\d.]+)", o, re.M)}
        print(f"    {v}", flush=True)
        if len(v) != 5:
            raise RuntimeError(o[-400:])
        return v

    parts = a.parts.split(",")
    for s in a.setups.split(","):
        m, cards = s.split(":")
        tag, pair = s.replace(":", "_"), "+" in cards
        lim = limits[m]["two" if pair else "one"]
        most = lambda n: max(lim["16"][str(n)], lim["8"][str(n)])
        if "one" in parts:
            def f():
                x = loaded(m, cards, 1, 65536)
                r = {"index": x["index_bits"], "client": [client(k) for k in range(2)] if a.client else []}
                q = subprocess.run([sys.executable, "-B", os.path.join(HERE, "ctx_speed.py"), url, os.path.join(a.out, "tmp.json"), "2048", "8192", "32768"], capture_output=True, text=True)
                print("    " + q.stdout.strip().replace("\n", "\n    "), flush=True)
                r["reads"] = json.load(open(os.path.join(a.out, "tmp.json")))
                return r
            part(tag + "-one", f)
        for name, n in (("two", 2), ("four", 4)):
            if name not in parts:
                continue
            def f(n=n):
                x = loaded(m, cards, n, 131072)
                r = {"index": x["index_bits"], "write": mixes(m, "write", "--n", ",".join(map(str, range(1, n + 1))), "--depths", "0,16000"),
                     "read": [mixes(m, "mix", "--readers", k, "--writers", 0, "--size", 60000) for k in ((1, 2) if n == 2 else (4,))], "both": {}}
                before = conf.load(quiet=True)["balance"]
                try:
                    for b in ("writing", "balanced", "reading"):
                        get(url + "/neo/settings", {"changes": {"balance": b}})
                        r["both"][b] = [mixes(m, "mix", "--readers", k, "--writers", n - k, "--size", 60000) for k in ((1,) if n == 2 else (1, 2, 3))]
                finally:
                    get(url + "/neo/settings", {"changes": {"balance": before}})
                return r
            part(f"{tag}-{name}", f)
        if "long" in parts:
            def f():
                x = loaded(m, cards, 1, 1048576)
                return {"index": x["index_bits"], "grow": grow(url, x["name"], STEPS)}
            part(tag + "-long", f)
        if "deep" in parts:  # several long conversations at once, each with the longest context there is for so many
            for n, depth in ((2, 200000), (4, 100000)):
                def f(n=n, depth=depth):
                    x = loaded(m, cards, n, most(n))
                    return {"index": x["index_bits"], "context": most(n), "write": mixes(m, "write", "--n", ",".join(map(str, range(1, n + 1))), "--depths", depth, "--tokens", 1500)}
                part(f"{tag}-deep{n}", f)
    print("MATRIXDONE", flush=True)


if __name__ == "__main__":
    main()
