#!/usr/bin/env python3
"""cell_overlap.py DUMP: how much the sparse-attention block selections of neighbouring query tokens overlap.
DUMP is written by SOLO_DUMP_CELLS (model.cu): per chunk int32 T, lmax, ncell[T], cells[T][lmax]."""
import sys
import numpy as np

raw = np.fromfile(sys.argv[1], dtype=np.int32)
sets = []
i = 0
while i < raw.size:
    T, lmax = int(raw[i]), int(raw[i + 1])
    i += 2
    nc = raw[i:i + T]
    i += T
    cl = raw[i:i + T * lmax].reshape(T, lmax)
    i += T * lmax
    for t in range(T):
        n = int(nc[t])
        if n <= 0:
            sets.append(None)
            continue
        nb = (n // 4) * 4
        sets.append(frozenset((cl[t, :nb:4] // 4).tolist()))
print(f"tokens {len(sets)}, sparse {sum(s is not None for s in sets)}")
for d in (1, 2, 4, 8, 16, 32, 64):
    r = [len(sets[t] & sets[t + d]) / len(sets[t]) for t in range(len(sets) - d)
         if sets[t] is not None and sets[t + d] is not None]
    if r:
        print(f"shift {d:3d}: shared fraction mean {np.mean(r):.3f}  p10 {np.percentile(r, 10):.3f}")
for g in (2, 4, 8, 16, 32):
    r = []
    for t0 in range(0, len(sets) - g + 1, g):
        grp = sets[t0:t0 + g]
        if any(s is None for s in grp):
            continue
        u = frozenset().union(*grp)
        r.append(len(u) / np.mean([len(s) for s in grp]))
    if r:
        print(f"group {g:2d}: union / single mean {np.mean(r):.2f}  p90 {np.percentile(r, 90):.2f}  "
              f"(key reads per token vs alone: {np.mean(r) / g:.3f})")
