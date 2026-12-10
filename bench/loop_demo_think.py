#!/usr/bin/env python3
"""loop_demo_think.py URL OUT.json: the loop guard inside a reasoning block. The raw prompt (/completion) opens the
assistant's <think> block with a sentence repeated 8 times, so greedy decoding keeps repeating it; shows off, report,
nudge (escalate 512), end_reasoning and stop. A seeded loop: it shows the mechanics, not a natural loop."""
import json
import sys
import urllib.request

url, out = sys.argv[1], sys.argv[2]
prompt = ("<|im_start|>user\nWhat is 12 * 12? Answer in one line.<|im_end|>\n<|im_start|>assistant\n<think>\n" +
          "I need to verify this once more.\n" * 8)
res = []
for guard in ("off", "report", {"mode": "nudge", "escalate": 512}, "end_reasoning", "stop"):
    body = {"prompt": prompt, "n_predict": 3000, "temperature": 0, "_in_think": True, "loop_guard": guard,
            "cache_prompt": False}
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        d = json.load(f)
    text = d["choices"][0]["text"]
    k = text.find("</think>")
    rec = {"guard": guard, "tokens": d["usage"]["completion_tokens"], "finish": d["choices"][0]["finish_reason"],
           "loop_detected": d.get("loop_detected"), "loop_stats": d.get("loop_stats"),
           "think_end_at_char": k, "around_think_end": text[max(0, k - 200):k + 300] if k >= 0 else None,
           "tail": text[-300:]}
    res.append(rec)
    print(json.dumps({x: rec[x] for x in ("guard", "tokens", "finish", "loop_detected", "think_end_at_char")}),
          json.dumps(rec["loop_stats"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
