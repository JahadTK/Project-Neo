#!/usr/bin/env python3
"""The step-cost report from bench_steps' output, the routing dumps and the tensor sizes.

    python bench/step_report.py DIR

DIR holds steps.csv (bench_steps with SOLO_PROF=1), steps-wall.csv (the same without the profiler, for honest wall
times), steps-32k.csv (prompt slices up to 2048: bench_steps --batch 2048), tensors.csv (bench/gguf_tensors.py) and
eids-*.bin (SOLO_DUMP_EIDS of solo_cli on several different texts: the experts each token chose, per layer).
Writes DIR/report.md and DIR/steps.png. Needs numpy and matplotlib."""
import csv
import glob
import os
import random
import struct
import sys

import numpy as np

D = sys.argv[1]
WEIGHT = ["hc_pre_attn", "gdn_in_mm", "gdn_out_mm", "a_qkv", "attn", "hc_pre_ffn", "router", "experts", "ffn", "head"]
ATTN = ["a_prep", "a_idxpool", "a_select", "a_fetch", "a_attend"]
HOST = ["host_rows"]


def load(name):
    rows = []
    p = os.path.join(D, name)
    if not os.path.exists(p):
        return rows
    for line in open(p):
        if line.startswith("depth"):
            continue
        a = line.strip().split(",")
        r = {"depth": int(a[0]), "n": int(a[1]), "path": a[2], "wall": float(a[4]), "best": float(a[5]), "parts": {}}
        for kv in a[6:]:
            k, v = kv.split("=")
            r["parts"][k] = float(v)
        rows.append(r)
    return rows


prof, wall, w32 = load("steps.csv"), load("steps-wall.csv"), load("steps-32k.csv")
wall_of = {(r["depth"], r["n"]): r["wall"] for r in wall} or {(r["depth"], r["n"]): r["wall"] for r in prof}

# ---- weights: bytes per layer, dense and per expert
dense, per_expert, n_exp = {}, {}, 256
other_dense = 0
for r in csv.DictReader(open(os.path.join(D, "tensors.csv"))):
    name, b = r["name"], int(r["bytes"])
    if name.startswith("blk."):
        L = int(name.split(".")[1])
        if "_exps." in name:
            n_exp = int(r["shape"].split("x")[-1])
            per_expert[L] = per_expert.get(L, 0) + b / n_exp
        elif name.startswith(f"blk.{L}.nextn") or "ngram" in name:
            pass
        else:
            dense[L] = dense.get(L, 0) + b
    elif name.startswith("output"):
        other_dense += b
layers = sorted(per_expert)

# ---- routing: experts per layer for consecutive tokens of one text, and for tokens of different texts
convs = []
for f in sorted(glob.glob(os.path.join(D, "eids-*.bin"))):
    raw = open(f, "rb").read()
    T, nu = struct.unpack("<ii", raw[:8])
    rec = 8 + T * nu * 4
    nl = len(raw) // rec
    ids = np.frombuffer(raw, dtype=np.int32).reshape(nl, rec // 4)[:, 2:].reshape(nl, T, nu)
    convs.append(ids)
random.seed(1)
NS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512]


def union_consecutive(n, trials=200):
    out = []
    for _ in range(trials):
        c = random.choice(convs)
        T = c.shape[1]
        if n > T:
            return float("nan")
        i = random.randrange(0, T - n + 1)
        out.append(np.mean([len(np.unique(c[l, i:i + n])) for l in range(c.shape[0])]))
    return float(np.mean(out))


def union_mixed(n, trials=200):
    out = []
    for _ in range(trials):
        picks = [(random.randrange(len(convs)), None) for _ in range(n)]
        sets = []
        for l in range(convs[0].shape[0]):
            s = set()
            for k, _ in picks:
                c = convs[k]
                s.update(c[l, random.randrange(c.shape[1])].tolist())
            sets.append(len(s))
        out.append(np.mean(sets))
    return float(np.mean(out))


U_c = {n: union_consecutive(n) for n in NS}
U_m = {n: union_mixed(n) for n in NS if n <= 64}
dense_total = sum(dense.values()) + other_dense
mean_expert = float(np.mean([per_expert[l] for l in layers]))


def bytes_read(u):
    return dense_total + u * mean_expert * len(layers)


# ---- tables
out = ["# Step cost on one P100 (ISTA IQ3_XXS, 64K context)", ""]
out.append(f"Clocks: free-running (application clocks could not be set without root); SM clock during the runs "
           f"{open(os.path.join(D, 'clocks.csv')).read().count('1328 MHz')} s at 1328 MHz of "
           f"{len(open(os.path.join(D, 'clocks.csv')).readlines())} s sampled, the rest 1290-1316 MHz (power limit 175 W).")
out.append("")
for depth in sorted({r["depth"] for r in prof}):
    out.append(f"## Depth {depth} tokens")
    out.append("")
    out.append("| n | path | step ms | ms per column | weights | attention | n-gram (host) | rest | experts/layer (consecutive) | weight GB read |")
    out.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted((x for x in prof if x["depth"] == depth), key=lambda x: x["n"]):
        p = r["parts"]
        w = sum(p.get(k, 0) for k in WEIGHT)
        a = sum(p.get(k, 0) for k in ATTN)
        h = sum(p.get(k, 0) for k in HOST)
        tot = wall_of.get((depth, r["n"]), r["wall"])
        rest = sum(p.values()) - w - a - h
        u = U_c.get(r["n"], float("nan"))
        gb = bytes_read(min(u, n_exp)) / 1e9 if u == u else float("nan")
        out.append(f"| {r['n']} | {r['path']} | {tot:.1f} | {tot / r['n']:.2f} | {w:.1f} | {a:.2f} | {h:.3f} | {rest:.1f} | "
                   f"{u:.1f} | {gb:.2f} |")
    out.append("")
out.append("Weights: the matrix work (dense projections, router, experts, shared expert, head). Attention: K/V writes, the "
           "indexer, the attention itself. Rest: GDN recurrence, norms, mixing. Parts from the profiler's events (which add "
           "about 1 ms); step ms from the run without them.")
out.append("")
out.append("## Experts touched per layer: consecutive tokens of one text against tokens of different texts")
out.append("")
out.append("| n | consecutive | different texts | ratio |")
out.append("| ---: | ---: | ---: | ---: |")
for n in NS:
    if n in U_m:
        out.append(f"| {n} | {U_c[n]:.1f} | {U_m[n]:.1f} | {U_m[n] / U_c[n]:.2f} |")
out.append("")
out.append(f"({len(convs)} texts of 512 tokens, model answers from the draft corpus; 8 of {n_exp} experts per token; "
           f"one expert of one layer is {mean_expert / 1e6:.2f} MB on average, the dense weights {dense_total / 1e9:.2f} GB.)")
out.append("")
if w32:
    out.append("## Prompt slices (64K context, batch 2048, depth 1K)")
    out.append("")
    out.append("| C | depth | ms | tokens/s |")
    out.append("| ---: | ---: | ---: | ---: |")
    for r in sorted(w32, key=lambda x: (x["depth"], x["n"])):
        out.append(f"| {r['n']} | {r['depth']} | {r['wall']:.1f} | {r['n'] / r['wall'] * 1e3:.0f} |")
    out.append("")
open(os.path.join(D, "report.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")

# ---- chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for depth in sorted({r["depth"] for r in prof}):
    xs = sorted({r["n"] for r in prof if r["depth"] == depth})
    ys = [wall_of.get((depth, n)) for n in xs]
    ax[0].plot(xs, ys, marker="o", label=f"depth {depth}")
    ax[1].plot(xs, [y / x for x, y in zip(xs, ys)], marker="o", label=f"depth {depth}")
for a in ax:
    a.set_xscale("log", base=2)
    a.set_xlabel("columns in the step (n)")
    a.grid(True, alpha=0.3)
    a.legend()
ax[0].set_yscale("log")
ax[0].set_ylabel("step time, ms")
ax[1].set_ylabel("ms per column")
ax[0].set_title("Forward step time against columns (n <= 16 verify path, larger prompt path)")
ax[1].set_title("Cost per column")
fig.tight_layout()
fig.savefig(os.path.join(D, "steps.png"), dpi=110)
print("\n".join(out))
