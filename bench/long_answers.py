#!/usr/bin/env python3
"""long_answers.py URL OUT: a few long answers (reasoning off) from a Project Neo server, saved as text for a
coherence read. Used for precision tests (e.g. the half2 path), next to the perplexity and GPQA gates."""
import json
import sys
import time
import urllib.request

url, out = sys.argv[1], sys.argv[2]
prompts = [
    "Write a complete C# MonoBehaviour for a 2D platformer character controller: ground check, coyote time, "
    "jump buffering, variable jump height and wall sliding. Explain each part after the code.",
    "Explain how a B-tree insertion works, step by step, including node splits, with a worked example inserting "
    "the keys 10, 20, 5, 6, 12, 30, 7, 17 into a B-tree of order 3. Then compare B-trees and B+ trees.",
    "Write a short story (about 800 words) about a lighthouse keeper who discovers that the light is being used "
    "to send messages to someone across the sea.",
]
with open(out, "w") as f:
    for i, p in enumerate(prompts):
        body = {"model": "solo", "messages": [{"role": "user", "content": p}], "max_tokens": 1800,
                "temperature": 0, "reasoning_effort": "none"}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.load(r)
        msg = res["choices"][0]["message"]["content"]
        n = res["usage"]["completion_tokens"]
        f.write(f"===== prompt {i} ({n} tokens, {time.time() - t:.1f} s, finish "
                f"{res['choices'][0]['finish_reason']})\n{msg}\n\n")
        print(f"prompt {i}: {n} tokens, finish {res['choices'][0]['finish_reason']}")
