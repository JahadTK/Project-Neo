#!/usr/bin/env python3
"""needle_long.py URL TEXT TOKENS [DEPTHS] [GEN]: one code hidden at a depth (fraction) of a ~TOKENS-token document cut
from the file TEXT, one request per depth, reasoning off, greedy. GEN > 0: also ask for a long answer of about GEN tokens
after the code (a write near the end of the context). Prints one line per request and the server's free VRAM."""
import json, sys, time, urllib.request
url, path, want = sys.argv[1], sys.argv[2], int(sys.argv[3])
depths = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0.02,0.3,0.6,0.97").split(",")]
gen = int(sys.argv[5]) if len(sys.argv) > 5 else 0
text = open(path, encoding="utf-8", errors="replace").read()
codes = ["AMBER-FALCON-7316", "COPPER-HERON-2958", "INDIGO-LYNX-4407", "SILVER-OTTER-8125", "CRIMSON-IBEX-6093"]


def post(p, body):
    r = urllib.request.Request(url + p, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=7200) as f:
        return json.load(f)


def stats():
    with urllib.request.urlopen(url + "/stats") as f:
        return json.load(f)


# characters per token, measured on this text
probe = post("/v1/completions", {"prompt": text[:200000][:30000], "max_tokens": 1, "temperature": 0})
cpt = 30000 / probe["usage"]["prompt_tokens"]
ok = 0
for i, d in enumerate(depths):
    code = codes[i % len(codes)]
    hay = text[:int(want * cpt)]
    for _ in range(4):  # the density changes along the text: correct the cut from the error message or the last count
        cut = hay.rfind("\n", 0, int(len(hay) * d)) + 1
        doc = hay[:cut] + f"\nNote for the reader: the vault access code is {code}. Remember it.\n" + hay[cut:]
        q = ("Below is a long document. Somewhere in it is a note giving the vault access code.\n\n<document>\n" + doc +
             "\n</document>\n\nWhat is the vault access code mentioned in the document? " +
             ("Reply with the code only." if not gen else
              "Give the code first, then write a detailed, long explanation of what the code in the document does, file by file."))
        t = time.time()
        try:
            j = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "temperature": 0,
                                              "max_tokens": gen or 40, "reasoning_effort": "none"})
            break
        except urllib.error.HTTPError as e:
            m = e.read().decode()
            print("  ", e.code, m[:200], flush=True)
            n = int(m.split("prompt has ")[1].split()[0])
            hay = hay[:int(len(hay) * (want / n) * 0.995)]
    a = j["choices"][0]["message"]["content"].strip()
    tm, s = j["timings"], stats()
    ok += code in a
    print(f"depth {d}: {j['usage']['prompt_tokens']} prompt tokens, read {tm['prompt_per_second']:.0f} tok/s ({tm['prompt_ms'] / 1e3:.1f} s),"
          f" wrote {tm['predicted_n']} at {tm['predicted_per_second']:.1f} tok/s, finish {j['choices'][0]['finish_reason']}, ok={code in a},"
          f" {time.time() - t:.0f} s, VRAM free {s['vram_free'] >> 20} MiB (at start {s['vram_free_at_start'] >> 20}), answer {a[:60]!r}", flush=True)
print(f"needle: {ok}/{len(depths)}")
