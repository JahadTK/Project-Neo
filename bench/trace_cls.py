#!/usr/bin/env python3
"""trace_cls.py TRACE.csv [detail]: prompt-read trace: GPU seconds per kernel (name, grid, block), gaps, span"""
import csv, sys, re, collections
L = [l for l in open(sys.argv[1]) if not l.startswith("==")]
r = csv.reader(L); H = next(r); U = next(r)
ix = {h: i for i, h in enumerate(H)}
su = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
ks, kd = su[U[ix["Start"]]], su[U[ix["Duration"]]]
rows = []
for x in r:
    if len(x) <= ix["Name"] or not x[ix["Duration"]]: continue
    n = x[ix["Name"]]
    rows.append((float(x[0]) * ks, float(x[1]) * kd, n, x[ix["Grid X"]], x[ix["Grid Y"]], x[ix["Grid Z"]], x[ix["Block X"]]))
# the forward starts at the first k_xprep / hc kernel after load: take the last big gap (> 0.5 s) as the load/prompt border
rows.sort()
b = 0
for i in range(1, len(rows)):
    if rows[i][0] - (rows[i-1][0] + rows[i-1][1]) > 0.3 and i < len(rows) * 0.2: b = i
rows = rows[b:]
span = rows[-1][0] + rows[-1][1] - rows[0][0]
busy = sum(x[1] for x in rows)
ag = collections.defaultdict(lambda: [0, 0.0])
det = len(sys.argv) > 2
for s, d, n, gx, gy, gz, bx in rows:
    n = re.sub(r"\(.*", "", n).replace("void ", "").replace("solo::", "").replace("_GLOBAL__N__", "")
    n = re.sub(r"^.*::", "", n) if "<" not in n else n
    if n.startswith("[CUDA"): key = n
    else: key = f"{n} g{gx}x{gy if det else ''}x{gz} b{bx}"
    ag[key][0] += 1; ag[key][1] += d
print(f"span {span:.2f} s, GPU busy {busy:.2f} s, {len(rows)} ops")
for k, v in sorted(ag.items(), key=lambda t: -t[1][1])[:75]:
    print(f"{v[1]:8.3f} s {100*v[1]/busy:5.1f}%  n {v[0]:6d}  {1e3*v[1]/v[0]:8.3f} ms  {k}")
