#!/usr/bin/env python3
"""What drafting buys now: per request, tokens written per step, draft columns per step, and tokens accepted per draft
column. Standard library only.

    python3 bench/draft_yield.py http://127.0.0.1:8094 [EFFORT] [DEPTH_CHARS [TEXT]]

DEPTH_CHARS: put that many characters of TEXT (default bench/texts/ctx-text.txt) before each task, as a document the
task follows (the same prefix for every task), to write at depth: about 3.3 characters per token for that text.

Varied tasks (prose, code, a list, an edit, reasoning), greedy, 600 tokens each; the figures come from each response's
timings (steps, draft_n, draft_n_accepted, predicted_n)."""
import json
import sys
import urllib.request

url = sys.argv[1].rstrip("/")
effort = sys.argv[2] if len(sys.argv) > 2 else "off"
depth = int(sys.argv[3]) if len(sys.argv) > 3 else 0
prefix = ""
if depth:
    import os
    src = sys.argv[4] if len(sys.argv) > 4 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "texts", "ctx-text.txt")
    prefix = "Background document (not needed for the task below):\n\n" + open(src, encoding="utf-8").read()[:depth] + "\n\nTask: "
TASKS = [
    "Write about 400 words on why the sky is blue.",
    "Write a Python function that parses a CSV file with a header row into a list of dicts, with type hints and a docstring.",
    "List twenty countries in Europe with their capitals, one per line as 'Country: Capital'.",
    "Rewrite this sentence in five different styles: 'The meeting was moved to Thursday because the room was not free.'",
    "A train leaves at 09:40 and arrives at 13:15. It stops for 7 minutes twice. How long is it moving? Explain step by step.",
    "Explain how TCP's three-way handshake works and why it has three steps.",
    "Translate into German: 'The weather was cold, but we walked to the old bridge anyway and watched the boats.'",
    "Write a short bash script that finds the ten largest files under a folder and prints their sizes.",
]
tot = {"steps": 0, "draft_n": 0, "draft_n_accepted": 0, "predicted_n": 0, "ms": 0.0}
print(f"{'task':<48} tok  steps tok/step  drafted acc  acc/draft  tok/s")
for t in TASKS:
    b = json.dumps({"messages": [{"role": "user", "content": prefix + t}], "max_tokens": 600, "temperature": 0, "reasoning_effort": effort}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=900))
    m = r["timings"]
    if depth and t == TASKS[0]:
        print(f"(depth: {m.get('prompt_n', '?')} prompt tokens)")
    for k in ("steps", "draft_n", "draft_n_accepted", "predicted_n"):
        tot[k] += m[k]
    tot["ms"] += m["predicted_ms"]
    print(f"{t[:47]:<48} {m['predicted_n']:4d} {m['steps']:5d} {m['predicted_n'] / max(1, m['steps']):7.2f} {m['draft_n']:8d} {m['draft_n_accepted']:4d} "
          f"{m['draft_n_accepted'] / max(1, m['draft_n']):9.2f} {m['predicted_per_second']:6.1f}")
print(f"{'all':<48} {tot['predicted_n']:4d} {tot['steps']:5d} {tot['predicted_n'] / tot['steps']:7.2f} {tot['draft_n']:8d} {tot['draft_n_accepted']:4d} "
      f"{tot['draft_n_accepted'] / max(1, tot['draft_n']):9.2f} {tot['predicted_n'] / tot['ms'] * 1e3:6.1f}")
print(f"draft columns per step {tot['draft_n'] / tot['steps']:.2f}; ms per step {tot['ms'] / tot['steps']:.2f}")
