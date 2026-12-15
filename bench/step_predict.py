#!/usr/bin/env python3
"""Predicted speeds for several conversations per card, from the measured step-cost curve (bench/step_report.py's inputs).

    python bench/step_predict.py DIR [DEPTH]

Model: one step carries every conversation's columns (and a prompt slice, if any) in one forward call; its time is the
measured wall time at that many columns (interpolated in log-log), with the experts' share raised by how many more distinct
experts columns of different conversations touch than consecutive columns of one (the routing study). Drafting: each
conversation adds K draft columns, each accepted with the measured rate."""
import math
import os
import sys

D = sys.argv[1]
DEPTH = int(sys.argv[2]) if len(sys.argv) > 2 else 16384


def rows(name):
    out = {}
    for line in open(os.path.join(D, name)):
        if line.startswith("depth"):
            continue
        a = line.strip().split(",")
        if int(a[0]) != DEPTH and name != "slices-65536.csv":
            continue
        out[int(a[1])] = {"wall": float(a[4]), "parts": dict((k, float(v)) for k, v in (x.split("=") for x in a[6:]))}
    return out


wall, prof = rows("steps-wall.csv"), rows("steps.csv")
for n, r in rows("slices-65536.csv").items():
    wall.setdefault(n, r)
xs = sorted(wall)


def t(n):
    """Step ms at n columns, log-log interpolation of the measured points."""
    if n in wall:
        return wall[n]["wall"]
    lo = max(x for x in xs if x < n)
    hi = min(x for x in xs if x > n)
    f = (math.log(n) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return math.exp(math.log(wall[lo]["wall"]) * (1 - f) + math.log(wall[hi]["wall"]) * f)


# distinct experts per layer: consecutive tokens of one text and tokens of different texts (step_report.py's table)
U_c = {1: 8.0, 2: 12.8, 3: 16.7, 4: 20.2, 6: 26.8, 8: 32.0, 12: 41.7, 16: 48.8, 24: 60.5, 32: 70.0, 48: 85.2, 64: 96.2}
U_m = {1: 8.0, 2: 15.1, 3: 21.4, 4: 27.3, 6: 37.5, 8: 46.4, 12: 61.1, 16: 72.8, 24: 90.9, 32: 104.2, 48: 122.9, 64: 136.0}


def experts_ms(n):
    """The experts' part of a step at n columns (profiled; interpolated)."""
    ks = sorted(prof)
    if n in prof:
        return prof[n]["parts"].get("experts", 0)
    lo = max(k for k in ks if k < n)
    hi = min(k for k in ks if k > n)
    f = (n - lo) / (hi - lo)
    return prof[lo]["parts"]["experts"] * (1 - f) + prof[hi]["parts"]["experts"] * f


def U(table, n):
    ks = sorted(table)
    if n in table:
        return table[n]
    lo = max([k for k in ks if k < n] or [ks[0]])
    hi = min([k for k in ks if k > n] or [ks[-1]])
    if lo == hi:
        return table[lo]
    f = (n - lo) / (hi - lo)
    return table[lo] * (1 - f) + table[hi] * f


PER_EXPERT = None  # ms for one distinct expert in all 40 layers, from n = 1 (8 experts)


def t_now(n):
    """As the engine is: experts are computed per (token, expert) slot, so it does not matter whether the columns are one
    sequence or several conversations (beyond L2 hits)."""
    return t(n)


def t_amort(n, convs, cols_each):
    """Best case for a grouped expert kernel: the experts' time follows the distinct experts touched, each decoded once for
    all its columns; everything else as measured. Distinct experts: convs independent groups of cols_each consecutive
    columns."""
    u = min(256.0, U(U_m, convs) * U(U_c, cols_each) / 8.0)
    return t(n) - experts_ms(n) + PER_EXPERT * u


ACC = 0.78  # accepted tokens per draft column, measured (effort off)
DRAFT = 1.64  # draft columns per step, measured
PER_EXPERT = experts_ms(1) / 8.0
print(f"Depth {DEPTH}. One conversation alone today: {1 + DRAFT * ACC:.2f} tokens per step at {t(1 + DRAFT):.1f} ms "
      f"= {(1 + DRAFT * ACC) / t(1 + DRAFT) * 1e3:.0f} tok/s (measured: 112). One expert in all layers: {PER_EXPERT:.3f} ms.")
print()
print("| conversations | drafts each | prompt slice | columns | step ms now | tok/s each | total | prompt tok/s | step ms grouped experts | tok/s each | total |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for N in (1, 2, 3, 4):
    for k in (0, 1, DRAFT):
        for C in (0, 16, 64, 256):
            cols = N * (1 + k)
            n = cols + C
            tok = 1 + k * ACC
            a = t_now(n)
            b = t_amort(n, N + (C > 0), 1 + k) if n <= 16 else a  # above 16 the prompt path already groups experts
            print(f"| {N} | {k:.2f} | {C} | {n:.1f} | {a:.1f} | {tok / a * 1e3:.0f} | {N * tok / a * 1e3:.0f} | "
                  f"{C / a * 1e3 if C else 0:.0f} | {b:.1f} | {tok / b * 1e3:.0f} | {N * tok / b * 1e3:.0f} |")
