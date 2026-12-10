#!/usr/bin/env python3
"""cmp_logits.py REF_PREFIX OURS_PREFIX: compare prompt logits and greedy continuations of llama.cpp (ref_llama)
and Project Neo (solo_cli). Reports per-position top-1 agreement, KL(ref||ours), max |logit diff|, and how many greedy
tokens match before the first divergence."""
import sys
import numpy as np

ref, ours = sys.argv[1], sys.argv[2]
V = 248320
a = np.fromfile(ref + ".logits", dtype=np.float32).reshape(-1, V)
b = np.fromfile(ours + ".logits", dtype=np.float32).reshape(-1, V)
n = min(len(a), len(b))
a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)


def logsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


la, lb = logsm(a), logsm(b)
pa = np.exp(la)
kl = (pa * (la - lb)).sum(axis=1)
top_a, top_b = a.argmax(1), b.argmax(1)
agree = (top_a == top_b).mean()
maxdiff = np.abs(a - b).max(axis=1)
print(f"positions {n}: top-1 agreement {agree*100:.1f}%  KL mean {kl.mean():.2e} max {kl.max():.2e}  "
      f"max|dlogit| mean {maxdiff.mean():.3f} max {maxdiff.max():.3f}")
bad = np.where(top_a != top_b)[0]
if len(bad):
    for i in bad[:10]:
        print(f"  pos {i}: ref top {top_a[i]} ({a[i, top_a[i]]:.3f}, ours {b[i, top_a[i]]:.3f})  ours top {top_b[i]} "
              f"({b[i, top_b[i]]:.3f}, ref {a[i, top_b[i]]:.3f})")
try:
    ga = [int(x) for x in open(ref + ".gen").read().split()]
    gb = [int(x) for x in open(ours + ".gen").read().split()]
    m = 0
    while m < min(len(ga), len(gb)) and ga[m] == gb[m]:
        m += 1
    print(f"greedy: {m} of {min(len(ga), len(gb))} tokens identical before the first difference")
except FileNotFoundError:
    pass
