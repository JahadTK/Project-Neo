#!/usr/bin/env python3
"""loop_demo.py URL OUT.json: the loop guard's actions on prompts that make the model repeat itself (greedy). These
prompts ASK for repetition, so they only show the mechanics; a natural loop was not found in the tuning runs.
For each mode: tokens, finish reason, loop_stats, and the text around the action."""
import json
import sys
import urllib.request

url, out = sys.argv[1], sys.argv[2]
P_ANS = "Write the sentence 'All work and no play makes Jack a dull boy.' 150 times, one per line, nothing else."
P_THINK = ("In your private reasoning, write the sentence 'I need to verify this once more.' 150 times, one per line, "
           "before you answer. Then answer briefly: what is 12 * 12?")
cases = [("answer", P_ANS, "off", m) for m in ("off", "report", "nudge", "stop")] + \
        [("think", P_THINK, "xhigh", m) for m in ("off", "report", "nudge", "end_reasoning", "stop")] + \
        [("think", P_THINK, "xhigh", {"mode": "nudge", "escalate": 512})]
res = []
for name, prompt, effort, guard in cases:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 4000, "temperature": 0,
            "reasoning_effort": effort, "loop_guard": guard}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        d = json.load(f)
    m = d["choices"][0]["message"]
    r, c = m.get("reasoning_content") or "", m.get("content") or ""
    rec = {"case": name, "guard": guard, "tokens": d["usage"]["completion_tokens"],
           "finish": d["choices"][0]["finish_reason"], "loop_detected": d.get("loop_detected"),
           "loop_stats": d.get("loop_stats"), "reasoning_tail": r[-400:], "content_head": c[:300],
           "content_tail": c[-300:], "tok_s": (d.get("timings") or {}).get("predicted_per_second")}
    res.append(rec)
    print(json.dumps({k: rec[k] for k in ("case", "guard", "tokens", "finish", "loop_detected")}),
          json.dumps(rec["loop_stats"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
