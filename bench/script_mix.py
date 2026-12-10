#!/usr/bin/env python3
"""script_mix.py LABEL=SET.jsonl ...: foreign-script characters (Cyrillic, Arabic, CJK, Thai, Devanagari, Hangul) per
1,000 generated tokens in English answers: a cheap measure of tail-token sampling ("word salad") per setup."""
import json
import re
import sys

PAT = re.compile("[Ѐ-ӿ؀-ۿ一-鿿฀-๿ऀ-ॿ가-힯]+")
for arg in sys.argv[1:]:
    lab, path = arg.split("=", 1)
    recs = [json.loads(l) for l in open(path) if l.strip()]
    runs = toks = 0
    per = []
    for r in recs:
        t = (r.get("reasoning") or "") + (r.get("content") or "")
        k = len(PAT.findall(t))
        runs += k
        toks += r["n_gen"]
        per.append(f"{r['id']}:{k}")
    print(f"{lab}: {len(recs)} answers, {toks} tokens, {runs} foreign-script runs = {1000 * runs / max(toks, 1):.2f} "
          f"per 1K tokens  ({' '.join(per)})")
