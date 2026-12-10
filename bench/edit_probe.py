#!/usr/bin/env python3
"""edit_probe.py URL STRATA_DIR [OUT.json]: runs upstream bench.py's two edit tasks once each and prints the drafting stats the server
reports (tokens, steps, drafted, accepted, tok/s), to tune lookup drafting on edits. OUT.json (optional):
the answers and timings, for comparing builds. BENCH_PY: the path to upstream Scream-P100's bench/bench.py."""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(os.environ["BENCH_PY"])))
import bench  # noqa: E402  (upstream's bench.py: its edit prompts)

url, root = sys.argv[1], sys.argv[2]
b = bench.Bench(url, "qwen4-35b-a3b", root, 3600) if hasattr(bench, "Bench") else None
if b is None:
    cls = [v for v in vars(bench).values() if isinstance(v, type) and hasattr(v, "edit_tasks")][0]
    b = cls(url, "qwen4-35b-a3b", root, 3600)
saved = []
for name, prompt, n in b.edit_tasks():
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "reasoning_effort": "none",
            "temperature": 0.0}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as f:
        d = json.load(f)
    t = d["timings"]
    print(f"{name}: {t['predicted_n']} tok, {t['steps']} steps ({t['predicted_n'] / max(t['steps'], 1):.2f} tok/step), "
          f"drafted {t['draft_n']}, accepted {t['draft_n_accepted']}, {t['predicted_per_second']:.1f} tok/s")
    saved.append({"name": name, "content": d["choices"][0]["message"].get("content"), "timings": t})
if len(sys.argv) > 3:
    json.dump(saved, open(sys.argv[3], "w"), indent=1)
