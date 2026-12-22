#!/usr/bin/env python3
"""Images next to other conversations, against a running server with image input (--mmproj) and two slots or more:

  test_images_live.py URL [API_KEY]

The card encodes an image in the memory that reading prompts uses. So: the picture is understood, it is encoded quickly, and conversations that
write or read on the same card meanwhile give the same tokens as alone. Start the server with NEO_CALIBRATE=0 NEO_PARK_GB=0."""
import base64
import json
import struct
import sys
import threading
import time
import urllib.request
import zlib

URL, KEY = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
BAD = 0


def ok(cond, name, detail=""):
    global BAD
    BAD += not cond
    print(("ok    " if cond else "FAIL  ") + name + (f"  ({detail})" if detail else ""), flush=True)


def png(w, h, color):
    rows = b"".join(b"\0" + b"".join(bytes(color(x, y)) for x in range(w)) for y in range(h))
    part = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows, 3)) + part(b"IEND", b"")


def ask(content, n=60, **kw):
    b = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "reasoning_effort": "off", "loop_guard": "off", "return_token_ids": True, **kw}
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})})
    t = time.time()
    with urllib.request.urlopen(r, timeout=900) as f:
        d = json.load(f)
    return d["token_ids"], d["choices"][0]["message"]["content"], d["timings"], time.time() - t


def picture(data, text):
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}, {"type": "text", "text": text}]


RED, GREEN, BLUE, WHITE = (220, 20, 20), (20, 170, 40), (30, 60, 220), (250, 250, 250)
halves = lambda seed: png(1100 + seed, 700, lambda x, y: RED if x < 550 else BLUE)
Q = "Which two colours does this picture show, from left to right? Two words."
_, a, t, s = ask(picture(halves(0), Q))
ok("red" in a.lower() and "blue" in a.lower() and a.lower().index("red") < a.lower().index("blue"), "a picture is understood", f"{a.strip()[:40]!r}, encoded in {t['image_encode_ms'] / 1e3:.2f} s, answered in {s:.1f} s")
ok(t["image_encode_ms"] < 3000 or "--slow" in sys.argv, "encoded quickly", f"{t['image_encode_ms']:.0f} ms")
disc = png(900, 900, lambda x, y: GREEN if (x - 450) ** 2 + (y - 450) ** 2 < 300 ** 2 else WHITE)
_, a, t, _ = ask(picture(disc, "Which shape is in this picture, and in which colour? A few words.") + picture(halves(1), "And " + Q))
ok("circle" in a.lower() and "green" in a.lower() and "red" in a.lower() and t["images_encoded"] == 2, "two pictures in one message", f"{a.strip()[:70]!r}")
_, a, t, _ = ask(picture(halves(0), Q))
ok(t["images_encoded"] == 0, "the same picture again is not encoded again")

T = ["Write a Python module with a small LRU cache class and unit tests.", "Explain how a suspension bridge carries its load, in 300 words."]
LONG = "Read this list, then name its last five lines and describe the list in 100 words.\n" + "\n".join(f"{i}: {i * 7919 % 100003}" for i in range(2500))
alone = [ask(x, 500)[0] for x in T] + [ask(LONG, 150)[0]]
for name, texts, n in (("write", T, 500), ("read a long prompt", [LONG], 150)):
    got, seen = {}, []
    if name != "write":
        for x in "[c] Say hello.", "[d] Say hello.":  # with NEO_PARK_GB=0 the prompt is forgotten and must be read again
            ask(x, 5)
    ts = [threading.Thread(target=lambda i=i, x=x: got.__setitem__(i, ask(x, n)[:3:2])) for i, x in enumerate(texts[:1])]
    [x.start() for x in ts]
    time.sleep(.3)
    k = 0
    while any(x.is_alive() for x in ts) and k < 6:
        k += 1
        _, a, t, _ = ask(picture(halves(10 * k + (0 if name == "write" else 5)), Q), 10)
        seen.append("red" in a.lower() and "blue" in a.lower())
    [x.join() for x in ts]
    want = alone[0] if name == "write" else alone[2]
    read = got[0][1]["prompt_n"]
    ok(got[0][0] == want and seen and all(seen) and (name == "write" or read > 20000), f"others {name} on the card meanwhile: the same answer as alone", f"{len(seen)} pictures, all understood: {all(seen)}; {read} tokens read")
ok(ask(T[1], 500)[0] == alone[1], "and a text afterwards is as before")
print("all passed" if not BAD else f"{BAD} FAILED")
sys.exit(BAD > 0)
