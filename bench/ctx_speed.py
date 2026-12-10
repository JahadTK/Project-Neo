#!/usr/bin/env python3
"""ctx_speed.py URL OUT.json [N ...]: prompt reading and decode speed at prompt lengths N (tokens, approximate: cut
from the ggml-cuda-12 text at ~3.37 characters per token), through the server's native /completion endpoint
(llama-server and solo_server both answer it with llama.cpp-style timings). 128 tokens generated, temperature 0.
A fresh prompt each time (a different slice of the text), so no prefix is reused. Also records the server's draft
stats (draft_n, draft_n_accepted, steps) and a hash of the generated text."""
import hashlib
import json
import sys
import time
import urllib.request

url, out = sys.argv[1], sys.argv[2]
sizes = [int(x) for x in sys.argv[3:]] or [2048, 8192, 32768]
text = open(sys.argv[0].rsplit("/", 1)[0] + "/texts/ctx-text.txt", encoding="utf-8").read()
res = []
off = 0
for n in sizes:
    chars = int(n * 3.37)
    if off + chars > len(text):
        off = 0
    prompt = text[off:off + chars]
    off += chars
    body = {"prompt": prompt, "n_predict": 128, "temperature": 0.0, "cache_prompt": False, "ignore_eos": True}
    req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as f:
        d = json.load(f)
    t = d.get("timings", {})
    r = {"target": n, "prompt_n": t.get("prompt_n"), "prompt_tok_s": round(t.get("prompt_per_second") or 0, 1),
         "decode_n": t.get("predicted_n"), "decode_tok_s": round(t.get("predicted_per_second") or 0, 2),
         "wall_s": round(time.time() - t0, 1), "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
         "steps": t.get("steps"), "text_hash": hashlib.sha1((d.get("content") or ((d.get("choices") or [{}])[0].get("text") or "")).encode()).hexdigest()[:12]}
    print(json.dumps(r), flush=True)
    res.append(r)
json.dump(res, open(out, "w"), indent=1)
