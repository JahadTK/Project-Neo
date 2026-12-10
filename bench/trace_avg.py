#!/usr/bin/env python3
"""trace_avg.py TRACE.csv: nvprof --print-gpu-trace --csv output; average duration (us) of each run of identical
consecutive kernel names (a "block"), or of the kReal kernels inside alternating pairs. Prints one line per block."""
import csv, sys, re

rows = []
with open(sys.argv[1]) as f:
    lines = [l for l in f if not l.startswith("==")]
r = csv.reader(lines)
hdr = next(r)
units = next(r)
di, ni = hdr.index("Duration"), hdr.index("Name")
scale = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}[units[di]]
for row in r:
    if len(row) <= ni or not row[di]:
        continue
    name = re.sub(r"\(.*", "", row[ni]).replace("void ", "")
    if name.startswith("[CUDA"):
        continue
    rows.append((name, float(row[di]) * scale))

# group into blocks: a new block starts when the set of names in a sliding pattern changes
blocks = []
i = 0
while i < len(rows):
    n = rows[i][0]
    j = i
    # alternating pair pattern A B A B ...
    if i + 3 < len(rows) and rows[i + 2][0] == n and rows[i + 1][0] != n and rows[i + 3][0] == rows[i + 1][0]:
        m = rows[i + 1][0]
        while j + 1 < len(rows) and rows[j][0] == n and rows[j + 1][0] == m:
            j += 2
        a = [d for _, d in rows[i:j:2]]
        b = [d for _, d in rows[i + 1:j:2]]
        blocks.append((f"{n} | {m}", len(a), sum(a) / len(a), sum(b) / len(b), sorted(b)[len(b) // 2]))
        i = j
        continue
    while j < len(rows) and rows[j][0] == n:
        j += 1
    d = [x for _, x in rows[i:j]]
    blocks.append((n, len(d), sum(d) / len(d), None, sorted(d)[len(d) // 2]))
    i = j
for b in blocks:
    if b[3] is None:
        print(f"{b[1]:5d} x {b[0]:40s} mean {b[2]:8.2f} us  median {b[4]:8.2f}")
    else:
        print(f"{b[1]:5d} x {b[0]:40s} first mean {b[2]:8.2f}  second mean {b[3]:8.2f} median {b[4]:8.2f} us")
