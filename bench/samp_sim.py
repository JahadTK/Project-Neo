#!/usr/bin/env python3
"""samp_sim.py MODEL.gguf LOGITS ROW TRIALS [fixed]: replays sample.cu's Gumbel-max draw (same hash, same float32 math) on one
logits row for many seeds and compares how often a foreign-script token wins with the row's exact softmax mass."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import solo_server as S  # noqa: E402

PAT = re.compile("[Ѐ-ӿ؀-ۿ一-鿿฀-๿ऀ-ॿ가-힯]")
tok, _, _ = S.build_tokenizer(S.read_gguf_kv(sys.argv[1]))
V = tok.get_vocab_size()
row, trials = int(sys.argv[3]), int(sys.argv[4])
fixed = len(sys.argv) > 5 and sys.argv[5] == "fixed"  # the 23-bit draw (fix of 2026-12-09)
l = np.fromfile(sys.argv[2], dtype=np.float32, count=V, offset=row * V * 4)
mask = np.array([bool(PAT.search(tok.decode([i], skip_special_tokens=False))) for i in range(V)])
p = np.exp((l - l.max()).astype(np.float64)); p /= p.sum()
print(f"row {row}: exact foreign mass {(p * mask).sum():.3e}, top-1 p {p.max():.3f}")
M = np.uint64(0xFFFFFFFFFFFFFFFF)


def mix32(x):
    x = x ^ (x >> np.uint64(33))
    x = x * np.uint64(0xff51afd7ed558ccd)
    x = x ^ (x >> np.uint64(33))
    x = x * np.uint64(0xc4ceb9fe1a85ec53)
    x = x ^ (x >> np.uint64(33))
    return (x & np.uint64(0xFFFFFFFF)).astype(np.uint32)


idx = np.arange(V, dtype=np.uint64)
lm = (l - l.max()).astype(np.float32)
wins_f = 0
ok = 0
with np.errstate(over="ignore"):
    for t in range(trials):
        seed = np.uint64((12345 ^ ((t + 1) * 0x2545F4914F6CDD1D)) & 0xFFFFFFFFFFFFFFFF)
        h = mix32(seed * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0) * np.uint64(0x100000001B3) + idx)
        if fixed:
            u = ((h >> np.uint32(9)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 8388608.0)
        else:
            u = ((h >> np.uint32(8)).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)
        g = lm - np.log(-np.log(u))
        w = int(np.argmax(g))
        wins_f += bool(mask[w])
        ok += 1
print(f"{ok} draws: foreign wins {wins_f} ({wins_f / ok:.3e}), expected {(p * mask).sum():.3e}")
