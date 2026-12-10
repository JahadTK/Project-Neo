#!/usr/bin/env python3
"""gpqa_run.py URL OUT.jsonl [--samples N] [--seed S] [--limit K]: score GPQA-Diamond (198 questions) against an
OpenAI-style server, one request at a time. Resumable: answers already in OUT.jsonl are skipped.

It follows LightEval 0.13's `gpqa:diamond` task, which ISTA-DASLab used for their model card:
- the same instruction and layout (gpqa_instruct_prompt in lighteval/tasks/tasks/gpqa.py);
- the correct answer placed at a random position among the four options (seeded here, so runs are repeatable);
- ISTA's sampling settings: temperature 1.0, top-p 1.0, top-k off, min-p 0; reasoning effort xhigh (server default).
The answer is the last 'Answer: X' in the reply (outside the reasoning); with none, the last standalone A-D on the
final line. A reply without a letter counts as wrong.

We run our own runner because LightEval 0.13 breaks with the venv's current litellm and huggingface_hub.
Needs a Hugging Face login (the dataset is gated)."""
import argparse, csv, json, os, random, re, sys, time, urllib.request
from huggingface_hub import hf_hub_download

INSTR = ("Answer the following multiple choice question. The last line of your response should be of the following "
         "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.")

ap = argparse.ArgumentParser()
ap.add_argument("url"); ap.add_argument("out")
ap.add_argument("--samples", type=int, default=1, help="answers per question (ISTA used 3)")
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--limit", type=int, default=0, help="only the first K questions (smoke tests)")
ap.add_argument("--model", default="qwen4-35b-a3b")
ap.add_argument("--max-tokens", type=int, default=60000)
a = ap.parse_args()

rows = list(csv.DictReader(open(hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset"),
                                encoding="utf-8")))
if a.limit:
    rows = rows[:a.limit]
done = set()
if os.path.exists(a.out):
    for line in open(a.out, encoding="utf-8"):
        r = json.loads(line); done.add((r["q"], r["s"]))


def letter(text):
    m = re.findall(r"Answer\s*:\s*\**\s*\(?([ABCD])\b", text)
    if m:
        return m[-1]
    last = text.strip().splitlines()[-1] if text.strip() else ""
    m = re.findall(r"\b([ABCD])\b", last)
    return m[-1] if m else None


with open(a.out, "a", encoding="utf-8") as fo:
    for qi, r in enumerate(rows):
        for s in range(a.samples):
            if (qi, s) in done:
                continue
            rng = random.Random(a.seed * 1000003 + qi * 101 + s)
            gold = rng.randint(0, 3)
            ch = [r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            ch.insert(gold, r["Correct Answer"])
            q = (f"{INSTR}\n\n{r['Question'].strip()}\n\n" +
                 "\n".join(f"{'ABCD'[k]}) {ch[k].strip()}" for k in range(4)))
            body = {"model": a.model, "messages": [{"role": "user", "content": q}], "max_tokens": a.max_tokens,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
            t0 = time.time()
            for attempt in range(3):
                try:
                    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=36000) as f:
                        d = json.load(f)
                    break
                except Exception as e:  # server restart or timeout: retry, then record the failure
                    print(f"q{qi} s{s} attempt {attempt}: {e}", file=sys.stderr, flush=True)
                    d = None; time.sleep(30)
            dt = time.time() - t0
            if d is None:
                rec = {"q": qi, "s": s, "error": True, "gold": "ABCD"[gold], "answer": None, "correct": False}
            else:
                m = d["choices"][0]["message"]; tm = d.get("timings", {})
                ans = letter(m.get("content") or "")
                rec = {"q": qi, "s": s, "gold": "ABCD"[gold], "answer": ans, "correct": ans == "ABCD"[gold],
                       "seconds": round(dt, 1), "tokens": d.get("usage", {}).get("completion_tokens"),
                       "finish": d["choices"][0].get("finish_reason"), "decode_tok_s": tm.get("predicted_per_second"),
                       "content_tail": (m.get("content") or "")[-300:]}
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(json.dumps({k: rec[k] for k in ("q", "s", "gold", "answer", "correct") }), flush=True)

recs = [json.loads(l) for l in open(a.out, encoding="utf-8")]
n = len(recs); ok = sum(r["correct"] for r in recs)
tok = [r["tokens"] for r in recs if r.get("tokens")]
sec = sum(r.get("seconds", 0) for r in recs)
print(f"GPQA-Diamond: {ok}/{n} = {100 * ok / max(n, 1):.2f}% | no letter {sum(r['answer'] is None for r in recs)} | "
      f"length-capped {sum(r.get('finish') == 'length' for r in recs)} | mean tokens {sum(tok) / max(len(tok), 1):.0f} | "
      f"{sec / 3600:.2f} h")
