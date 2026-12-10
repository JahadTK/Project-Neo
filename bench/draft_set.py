#!/usr/bin/env python3
"""draft_set.py OUT CORPUS.jsonl...: count the generated token ids of draft_corpus.py runs and write the ids in
descending frequency (ties: lower id first), one per line, so the first N lines are the N-token draft set
(SOLO_DRAFT_SET=OUT SOLO_DRAFT_VOCAB=N). Tokens never generated follow in id order to fill the vocabulary list
up to 65536. Prints coverage: the share of generated tokens inside the first N, counted on even prompts and
measured on odd ones (held out), for the current id-order set and the new one."""
import collections
import json
import sys

out, paths = sys.argv[1], sys.argv[2:]
cnt = collections.Counter()
recs = [json.loads(line) for p in paths for line in open(p)]
for r in recs:
    cnt.update(r["token_ids"])
order = sorted(cnt, key=lambda t: (-cnt[t], t))
seen = set(order)
fill = [t for t in range(65536 * 4) if t not in seen][: max(0, 65536 - len(order))]
ids = order + fill
with open(out, "w") as f:
    f.write("\n".join(str(t) for t in ids[:65536]) + "\n")
total = sum(cnt.values())
print(f"{len(recs)} generations, {total} tokens, {len(cnt)} distinct")
train = collections.Counter()
test = collections.Counter()
for r in recs:
    (train if r["k"] % 2 == 0 else test).update(r["token_ids"])
torder = sorted(train, key=lambda t: (-train[t], t))
tseen = set(torder)
tids = torder + [t for t in range(65536 * 4) if t not in tseen]
ntest = sum(test.values())
for n in (8192, 16384, 32768, 49152, 65536):
    s = set(tids[:n])
    held = sum(c for t, c in test.items() if t in s) / max(ntest, 1)
    base = sum(c for t, c in test.items() if t < n) / max(ntest, 1)
    print(f"N={n}: held-out coverage new {held * 100:.2f}%  id-order {base * 100:.2f}%")
