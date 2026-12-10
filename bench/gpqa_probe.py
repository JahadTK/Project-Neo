#!/usr/bin/env python3
"""gpqa_probe.py URL N [OUT]: time N GPQA-Diamond questions against an OpenAI-style server (one at a time) and report
reasoning/answer token counts, time, decode speed and the answer letter. For run-time estimates, not for scoring
(the score comes from LightEval). Needs a Hugging Face login (the dataset is gated)."""
import csv, json, random, re, sys, time, urllib.request
from huggingface_hub import hf_hub_download

url, n = sys.argv[1], int(sys.argv[2])
out = sys.argv[3] if len(sys.argv) > 3 else None
path = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset")
rows = list(csv.DictReader(open(path, encoding="utf-8")))
rng = random.Random(0)
res = []
for i, r in enumerate(rng.sample(rows, n)):
    opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
    order = list(range(4)); rng.shuffle(order)
    letters = "ABCD"
    correct = letters[order.index(0)]
    q = (r["Question"].strip() + "\n\n" + "\n".join(f"{letters[k]}) {opts[order[k]].strip()}" for k in range(4)) +
         "\n\nAnswer with the letter of the correct option, as 'Answer: X' on the last line.")
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}], "max_tokens": 60000,
            "temperature": 1.0, "top_p": 1.0}
    t0 = time.time()
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=36000) as f:
        d = json.load(f)
    dt = time.time() - t0
    m = d["choices"][0]["message"]
    ans = re.findall(r"Answer:\s*\(?([ABCD])", m.get("content") or "")
    tm = d.get("timings", {})
    rec = {"i": i, "seconds": round(dt, 1), "completion_tokens": d.get("usage", {}).get("completion_tokens"),
           "reasoning_chars": len(m.get("reasoning_content") or ""), "decode_tok_s": tm.get("predicted_per_second"),
           "prompt_tok_s": tm.get("prompt_per_second"), "draft_accept": tm.get("draft_n_accepted"),
           "draft_n": tm.get("draft_n"), "answer": ans[-1] if ans else None, "correct": correct,
           "finish": d["choices"][0].get("finish_reason")}
    res.append(rec)
    print(json.dumps(rec), flush=True)
tot = sum(r["completion_tokens"] or 0 for r in res)
sec = sum(r["seconds"] for r in res)
print(f"mean tokens {tot / len(res):.0f}, mean seconds {sec / len(res):.0f}, overall {tot / sec:.1f} tok/s, "
      f"right {sum(r['answer'] == r['correct'] for r in res)}/{len(res)}")
if out:
    json.dump(res, open(out, "w"), indent=1)
