#!/usr/bin/env python3
"""loop_probe.py URL OUT.jsonl Q[,Q...] [--max-tokens 40000] [--guard report] [--seed 1]: long GPQA-Diamond answers
(gpqa_run.py's prompt and sampling) with the loop guard in the given mode; saves the whole reply and loop_stats, to
find real loops for tuning the detector (the questions where llama.cpp's reference run hit its 60K cap: 15, 78, 79,
127, 130, 145). Report mode never changes the output."""
import csv, json, random, sys, time, urllib.request
from huggingface_hub import hf_hub_download

INSTR = ("Answer the following multiple choice question. The last line of your response should be of the following "
         "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.")
url, out, qs = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
opts = dict(zip(sys.argv[4::2], sys.argv[5::2]))
maxt, guard, seed = int(opts.get("--max-tokens", 40000)), opts.get("--guard", "report"), int(opts.get("--seed", 1))
rows = list(csv.DictReader(open(hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset"),
                                encoding="utf-8")))
for qi in qs:
    r = rows[qi]
    rng = random.Random(1234 * 1000003 + qi * 101 + 0)
    gold = rng.randint(0, 3)
    ch = [r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
    ch.insert(gold, r["Correct Answer"])
    q = f"{INSTR}\n\n{r['Question'].strip()}\n\n" + "\n".join(f"{'ABCD'[k]}) {ch[k].strip()}" for k in range(4))
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": maxt, "temperature": 1.0, "top_p": 1.0,
            "top_k": 0, "min_p": 0.0, "seed": seed, "loop_guard": guard}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=14400) as f:
        d = json.load(f)
    m = d["choices"][0]["message"]
    rec = {"id": f"q{qi}", "cat": "gpqa", "think": True, "n_gen": d["usage"]["completion_tokens"],
           "finish": d["choices"][0]["finish_reason"], "secs": round(time.time() - t, 1),
           "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "",
           "loop_stats": d.get("loop_stats"), "timings": d.get("timings")}
    open(out, "a").write(json.dumps(rec) + "\n")
    print(f"q{qi}: {rec['n_gen']} tokens, {rec['finish']}, {rec['secs']} s, loop {rec['loop_stats']}", flush=True)
