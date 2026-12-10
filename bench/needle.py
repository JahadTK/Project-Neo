#!/usr/bin/env python3
"""needle.py URL OUT [DEPTHS]: needle-in-a-haystack retrieval over ~34K tokens (the ggml-cuda-12 and vim9 texts
concatenated), one fact inserted at each depth (fraction of the text, default 0.1,0.5,0.9), reasoning off, greedy.
Prints whether each answer contains the code. Project Neo precision gate."""
import json, sys, time, urllib.request, os

url, out = sys.argv[1], sys.argv[2]
depths = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0.1,0.5,0.9").split(",")]
base = os.path.join(os.environ.get("NEO_DATA", os.path.expanduser("~/neo-data")), "")  # see bench/env.sh
hay = open(base + "ggml-cuda-12.txt", encoding="utf-8", errors="replace").read()
hay += "\n\n" + open(base + "vim9.txt", encoding="utf-8", errors="replace").read()[:20000]
codes = ["AMBER-FALCON-7316", "COPPER-HERON-2958", "INDIGO-LYNX-4407"]
res = []
with open(out, "w") as f:
    for d, code in zip(depths, codes):
        cut = hay.rfind("\n", 0, int(len(hay) * d)) + 1
        text = hay[:cut] + f"\nNote for the reader: the vault access code is {code}. Remember it.\n" + hay[cut:]
        q = ("Below is a long document. Somewhere in it is a note giving the vault access code.\n\n<document>\n" + text +
             "\n</document>\n\nWhat is the vault access code mentioned in the document? Reply with the code only.")
        body = {"model": "solo", "messages": [{"role": "user", "content": q}], "max_tokens": 40, "temperature": 0,
                "reasoning_effort": "none"}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=3600) as r:
            j = json.load(r)
        ans = j["choices"][0]["message"]["content"].strip()
        ok = code in ans
        line = f"depth {d}: prompt {j['usage']['prompt_tokens']} tokens, {time.time() - t:.1f} s, ok={ok}, answer {ans!r}"
        print(line, flush=True)
        f.write(line + "\n")
        res.append(ok)
print(f"needle: {sum(res)}/{len(res)}")
