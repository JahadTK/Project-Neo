#!/usr/bin/env python3
"""trace_dec.py TRACE.csv [PATTERN]: decode kernels from nvprof --print-gpu-trace --csv. Uses the last 60% of kernels
(the decode). Prints per-kernel count / mean / median duration (top 25 by total), and for kernels matching PATTERN
the mean duration grouped by the preceding kernel, with the mean gap (previous end -> start)."""
import csv, sys, re, statistics as st
from collections import defaultdict

pat = sys.argv[2] if len(sys.argv) > 2 else "hc_up_mix"
with open(sys.argv[1]) as f:
    lines = [l for l in f if not l.startswith("==")]
r = csv.reader(lines)
hdr = next(r)
units = next(r)
si, di, ni = hdr.index("Start"), hdr.index("Duration"), hdr.index("Name")
sc = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}
ss, ds = sc[units[si]], sc[units[di]]
rows = []
for row in r:
    if len(row) <= ni or not row[di] or row[ni].startswith("[CUDA"):
        continue
    name = re.sub(r"\(.*", "", row[ni]).replace("void ", "")
    name = re.sub(r"solo::(_GLOBAL__N__\w+::)?", "", name)
    rows.append((float(row[si]) * ss, float(row[di]) * ds, name))
rows = rows[int(len(rows) * 0.4):]
by = defaultdict(list)
for s, d, n in rows:
    by[n].append(d)
tot = sorted(by.items(), key=lambda kv: -sum(kv[1]))
print(f"{len(rows)} kernels; top by total time:")
for n, v in tot[:25]:
    print(f"  {sum(v)/1e3:8.2f} ms  {len(v):6d} x  mean {st.mean(v):7.2f}  median {st.median(v):7.2f} us  {n[:90]}")
grp = defaultdict(list)
for i in range(1, len(rows)):
    s, d, n = rows[i]
    if pat in n:
        ps, pd, pn = rows[i - 1]
        grp[pn].append((d, s - (ps + pd)))
print(f"\n{pat}: duration by preceding kernel (mean dur, mean gap)")
for pn, v in sorted(grp.items(), key=lambda kv: -len(kv[1])):
    print(f"  {len(v):5d} x  dur {st.mean(x for x, _ in v):7.2f}  gap {st.mean(g for _, g in v):6.2f} us  after {pn[:80]}")
