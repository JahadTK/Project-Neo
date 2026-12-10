#!/usr/bin/env python3
"""loop_tune.py: tunes Project Neo's loop detector (the same rule as engine/src/loopguard.h) offline.

  loop_tune.py MODEL.gguf OUT.json [--neg-files F ...] SET.jsonl [SET.jsonl ...]

Positives: hesitation.py answers that hit the token cap (finish "length") and whose tail repeats. Negatives: every
other answer, plus --neg-files (real source/markdown with legitimately repetitive structure), tokenized whole.
For each parameter set it reports, per answer, the first token index where the detector fires (or none).

Rule A (repeat): at token i, the last N tokens also occur at least R-1 more times, non-overlapping, ending within the
last W tokens (candidates from the 3-gram index, most recent first, at most C checked).
Rule B (diversity): distinct 4-grams / 4-grams among the last W tokens below a threshold (only once i >= W)."""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import solo_server as S  # noqa: E402  (its GGUF tokenizer)


def detect_a(toks, N, R, W, C=64):
    idx = defaultdict(list)
    for i in range(len(toks)):
        if i >= 2:
            key = (toks[i - 2], toks[i - 1], toks[i])
            if i >= N:
                cnt, last_ok = 1, i
                v = idx.get(key, ())
                tried = 0
                for e in reversed(v):
                    if e <= i - W:
                        break
                    if tried >= C:
                        break
                    tried += 1
                    if e > last_ok - N:
                        continue
                    if toks[e - N + 1:e + 1] == toks[i - N + 1:i + 1]:
                        cnt += 1
                        last_ok = e
                        if cnt >= R:
                            return i
            idx[key].append(i)
    return None


def detect_p(toks, span, minrep, window, C=32):
    """Rule P (periodic, the engine's rule): the last `span` tokens occurred before (most recent occurrence among at
    most C 3-gram candidates, within window/2); with P = the distance, the text is exactly P-periodic for at least
    max(2P, minrep) tokens back from i (three or more copies of one period)."""
    idx = defaultdict(list)
    for i in range(len(toks)):
        if i >= 2:
            key = (toks[i - 2], toks[i - 1], toks[i])
            if i + 1 >= minrep:
                tried = 0
                for e in reversed(idx.get(key, ())):
                    if tried >= C or i - e > window // 2:
                        break
                    tried += 1
                    if e < span - 1:
                        continue
                    if toks[e - span + 1:e + 1] == toks[i - span + 1:i + 1]:
                        P = i - e
                        need = max(2 * P, minrep)
                        r = 0
                        while r < need and i - r - P >= 0 and toks[i - r] == toks[i - r - P]:
                            r += 1
                        if r >= need:
                            return i
                        break
            idx[key].append(i)
    return None


def detect_b(toks, W, thr, n=4):
    cnt = defaultdict(int)
    distinct = 0
    grams = [tuple(toks[j:j + n]) for j in range(len(toks) - n + 1)]
    for i, g in enumerate(grams):
        if cnt[g] == 0:
            distinct += 1
        cnt[g] += 1
        if i >= W:
            o = grams[i - W]
            cnt[o] -= 1
            if cnt[o] == 0:
                distinct -= 1
            if distinct / W < thr:
                return i + n - 1
    return None


def main():
    model, out = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    negf, sets = [], []
    i = 0
    while i < len(args):
        if args[i] == "--neg-files":
            i += 1
            while i < len(args) and not args[i].endswith(".jsonl"):
                negf.append(args[i]); i += 1
            continue
        sets.append(args[i]); i += 1
    tok, _, _ = S.build_tokenizer(S.read_gguf_kv(model))
    items = []
    for path in sets:
        lab = os.path.basename(path).split(".")[0]
        for l in open(path):
            if not l.strip():
                continue
            r = json.loads(l)
            text = (r["reasoning"] + "\n</think>\n\n" if r["reasoning"] else "") + r["content"]
            items.append({"name": f"{lab}:{r['id']}", "pos": r["finish"] == "length",
                          "toks": tok.encode(text, add_special_tokens=False).ids})
    for f in negf:
        items.append({"name": "file:" + os.path.basename(f), "pos": False,
                      "toks": tok.encode(open(f, encoding="utf-8", errors="replace").read(),
                                         add_special_tokens=False).ids})
    print(f"{sum(x['pos'] for x in items)} positives, {sum(not x['pos'] for x in items)} negatives, "
          f"{sum(len(x['toks']) for x in items)} tokens", flush=True)
    res = {}
    for N in ((16, 32, 64) if "--all" in sys.argv else ()):
        for R in (3, 4):
            for W in (4096, 8192):
                k = f"A N={N} R={R} W={W}"
                res[k] = {x["name"]: detect_a(x["toks"], N, R, W) for x in items}
    for span in (16, 32):
        for minrep in (128, 256, 512):
            k = f"P span={span} minrep={minrep} W=8192"
            res[k] = {x["name"]: detect_p(x["toks"], span, minrep, 8192) for x in items}
    for W in (2048, 4096):
        for thr in (0.1, 0.2, 0.3, 0.4):
            k = f"B W={W} thr={thr}"
            res[k] = {x["name"]: detect_b(x["toks"], W, thr) for x in items}
    pos = {x["name"]: x["pos"] for x in items}
    lens = {x["name"]: len(x["toks"]) for x in items}
    print("| rule | TP | FN | FP | first fire on positives (token index) | false positives |")
    print("| --- | --- | --- | --- | --- | --- |")
    for k, d in res.items():
        tp = [n for n in d if pos[n] and d[n] is not None]
        fn = [n for n in d if pos[n] and d[n] is None]
        fp = [n for n in d if not pos[n] and d[n] is not None]
        print(f"| {k} | {len(tp)} | {len(fn)} | {len(fp)} | " + ", ".join(f"{n}@{d[n]}" for n in tp) +
              " | " + ", ".join(f"{n}@{d[n]}/{lens[n]}" for n in fp[:6]) + " |")
    json.dump({"pos": pos, "lens": lens, "res": res}, open(out, "w"))


if __name__ == "__main__":
    main()
