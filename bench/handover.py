#!/usr/bin/env python3
"""How long it takes to hand a conversation from a busy card to a free one, and that nothing is read again.

  handover.py URL OUT.json [TOKENS ...]          with ./neo in the current folder, no model loaded, cards 0 and 1 free

For each length: the conversation is read on card 0 and set aside there for another one; a copy of the model joins on card 1; the other
conversation writes on card 0, and the first goes on: on card 1."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def neo(*a):
    r = subprocess.run(["./neo", *a], capture_output=True, text=True, env=dict(os.environ, NEO_YES="1"))
    if r.returncode:
        raise SystemExit((r.stdout + r.stderr)[-500:])


def ask(url, messages, n):
    b = {"messages": messages, "max_tokens": n, "temperature": 0, "reasoning_effort": "off", "ignore_eos": True, "loop_guard": "off"}
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=3600) as f:
        return json.load(f)


def main():
    url, out, res = sys.argv[1].rstrip("/"), sys.argv[2], []
    text = open(os.path.join(HERE, "texts", "ctx-text.txt"), encoding="utf-8").read()
    for want in [int(x) for x in sys.argv[3:]] or [50_000, 250_000]:
        neo("load", "ista", "0", "--context", "768K", "--slots", "1")
        body = (text * (want * 4 // len(text) + 1))[:int(want * 3.0)]
        a = [{"role": "user", "content": body + "\n\nWhat is this text? One sentence."}]
        r = ask(url, a, 40)
        a += [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}, {"role": "user", "content": "And who might read it?"}]
        b = [{"role": "user", "content": "Write a long story about a lighthouse. " + body[:6000]}]
        ask(url, b, 20)
        neo("load", "ista", "1")
        t = threading.Thread(target=ask, args=(url, b, 3000))
        t.start()
        time.sleep(3)
        r2 = ask(url, a, 40)
        with urllib.request.urlopen(url + "/stats") as f:
            stats = json.load(f)
        res.append({"tokens": r["usage"]["prompt_tokens"], "prompt": r2["usage"]["prompt_tokens"], "read_again": r2["timings"]["prompt_n"], "timings": r2["timings"], "stats": stats})
        print(json.dumps({k: res[-1][k] for k in ("tokens", "prompt", "read_again")}), flush=True)
        t.join()
        neo("unload")
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
