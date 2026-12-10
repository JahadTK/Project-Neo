#!/usr/bin/env python3
"""samp_check.py MODEL.gguf LOGITS ROW COUNTS [TEMP]: compares the sampler kernel's draw counts (engine/tests/
test_sample) with the exact softmax of the row: chi-square over the tokens with expected count >= 5 (rest pooled),
the pooled tail, and the foreign-script mass."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import solo_server as S  # noqa: E402

PAT = re.compile("[Ѐ-ӿ؀-ۿ一-鿿฀-๿ऀ-ॿ가-힯]")
tok, _, _ = S.build_tokenizer(S.read_gguf_kv(sys.argv[1]))
V = tok.get_vocab_size()
row = int(sys.argv[3])
T = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
l = np.fromfile(sys.argv[2], dtype=np.float32, count=V, offset=row * V * 4).astype(np.float64) / T
c = np.fromfile(sys.argv[4], dtype=np.int32, count=V).astype(np.float64)
N = c.sum()
p = np.exp(l - l.max()); p /= p.sum()
e = p * N
big = e >= 5
chi = (((c[big] - e[big]) ** 2) / e[big]).sum()
rest_e, rest_c = e[~big].sum(), c[~big].sum()
chi += (rest_c - rest_e) ** 2 / max(rest_e, 1e-12)
dof = int(big.sum())
mask = np.array([bool(PAT.search(tok.decode([i], skip_special_tokens=False))) for i in range(V)])
z = (chi - dof) / np.sqrt(2 * dof) if dof else 0
print(f"row {row}, {int(N)} draws: chi2 {chi:.1f} on {dof} dof (z {z:+.2f}); tail (expected < 5 each): drawn "
      f"{int(rest_c)}, expected {rest_e:.2f}; foreign-script drawn {int(c[mask].sum())}, expected "
      f"{(p[mask].sum() * N):.3f}; top-1 freq {c.max() / N:.4f} vs p {p.max():.4f}")
