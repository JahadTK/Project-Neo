#!/usr/bin/env python3
"""Compare the text model's answer logits on an image prompt: llama.cpp (ref_mtmd) against the engine (solo_cli
--image-rows, teacher-forced on llama.cpp's greedy answer).

    ref_lm_compare.py REF_PREFIX OURS_PREFIX [N]

Per answer position (row 0 = the prompt's last): KL(ref || ours), top-1 agreement, and the greedy pick of each. N limits
the positions (default all).
"""
import sys

import numpy as np

V = 248320


def logsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


ref, ours = sys.argv[1], sys.argv[2]
a = np.fromfile(ref + ".logits", dtype=np.float32).reshape(-1, V).astype(np.float64)
b = np.fromfile(ours + ".logits", dtype=np.float32).reshape(-1, V).astype(np.float64)
n = min(len(a), len(b))
if len(sys.argv) > 3:
    n = min(n, int(sys.argv[3]))
a, b = a[:n], b[:n]
la, lb = logsm(a), logsm(b)
kl = (np.exp(la) * (la - lb)).sum(axis=1)
top_a, top_b = a.argmax(1), b.argmax(1)
agree = top_a == top_b
print("positions %d: KL mean %.5f, median %.5f, max %.5f (at %d); top-1 agreement %d/%d" % (
    n, kl.mean(), np.median(kl), kl.max(), int(kl.argmax()), int(agree.sum()), n))
first = int(np.argmin(agree)) if not agree.all() else n
print("first top-1 difference at position %s" % (first if first < n else "none"))
