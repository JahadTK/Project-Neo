#!/usr/bin/env python3
"""mvw_cmp.py A.bin B.bin M: compare two bench_mvw dumps (n = 1..16, n x M floats each) bit for bit per column.

Prints, per n, the columns that differ, their count of differing rows and the largest relative difference.
Standard library only."""
import array
import sys


def main():
    a = open(sys.argv[1], "rb").read()
    b = open(sys.argv[2], "rb").read()
    M = int(sys.argv[3])
    if len(a) != len(b) or len(a) != M * 136 * 4:
        print(f"size mismatch: {len(a)} {len(b)} (expected {M * 136 * 4})")
        return 1
    off = 0
    bad = 0
    for n in range(1, 17):
        diff = []
        for c in range(n):
            ca, cb = a[off:off + 4 * M], b[off:off + 4 * M]
            off += 4 * M
            if ca != cb:
                fa, fb = array.array("f", ca), array.array("f", cb)
                rows = 0
                rel = 0.0
                for x, y in zip(fa, fb):
                    if x != y or (x != x) != (y != y):
                        rows += 1
                        if x == x and y == y:
                            rel = max(rel, abs(x - y) / max(abs(x), 1e-30))
                diff.append(f"c{c}:{rows} rows, max rel {rel:.2e}")
        bad += len(diff)
        print(f"n={n:2d} " + ("identical" if not diff else "; ".join(diff)))
    print("ALL IDENTICAL" if bad == 0 else f"{bad} columns differ")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
