#!/usr/bin/env python3
"""tail_mass.py MODEL.gguf LOGITS [LOGITS ...]: per logits file (rows of n_vocab float32), the mean softmax mass at
temperature 1 on tokens whose text contains Cyrillic/Arabic/CJK/Thai/Devanagari/Hangul (foreign script for English
text), plus the mean mass outside the top 1000 tokens."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import solo_server as S  # noqa: E402

PAT = re.compile("[Ѐ-ӿ؀-ۿ一-鿿฀-๿ऀ-ॿ가-힯]")
tok, _, _ = S.build_tokenizer(S.read_gguf_kv(sys.argv[1]))
V = tok.get_vocab_size()
mask = None
for path in sys.argv[2:]:
    a = np.fromfile(path, dtype=np.float32)
    n = a.size // V if a.size % V == 0 else None
    if n is None:
        for v in range(V - 512, V + 4096):
            if a.size % v == 0 and a.size // v < 100000:
                n, V2 = a.size // v, v
                break
    else:
        V2 = V
    a = a.reshape(n, V2)
    if mask is None or mask.size != V2:
        mask = np.zeros(V2, dtype=bool)
        for i in range(min(V, V2)):
            if PAT.search(tok.decode([i], skip_special_tokens=False)):
                mask[i] = True
    a = a - a.max(axis=1, keepdims=True)
    p = np.exp(a.astype(np.float64))
    p /= p.sum(axis=1, keepdims=True)
    fm = (p * mask).sum(axis=1)
    ps = np.sort(p, axis=1)[:, ::-1]
    tail = ps[:, 1000:].sum(axis=1)
    print(f"{os.path.basename(path)}: {n} rows, V {V2}, foreign-script mass mean {fm.mean():.2e} "
          f"(max {fm.max():.2e}), mass outside top 1000 mean {tail.mean():.2e}, "
          f"expected foreign tokens per 1K at temp 1: {1000 * fm.mean():.2f}")
