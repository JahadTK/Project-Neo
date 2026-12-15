#!/usr/bin/env python3
"""Compare our encoder's stages with llama.cpp's, tensor by tensor.

    ref_compare.py REF_DIR OURS_DIR [--json OUT]

REF_DIR comes from dump_tensors (llama.cpp), OURS_DIR from test_vision with SOLO_VIS_DUMP. Both hold <name>.f32 in the
same layout ([token][channel]). Per stage: max abs error, max abs value, relative RMS error and cosine similarity
(whole tensor, and the worst single token).
"""
import json
import os
import sys

import numpy as np

STAGES = ["patch_bias", "inp_pos_emb", "kqv_out-0", "ffn_inp-0"] + ["layer_out-%d" % i for i in range(27)] + [
    "norm_b-27", "ffn_gelu", "embd"]


def load(d, name):
    p = os.path.join(d, name + ".f32")
    return np.fromfile(p, dtype=np.float32) if os.path.exists(p) else None


def main():
    ref, ours = sys.argv[1], sys.argv[2]
    rows = []
    for s in STAGES:
        a = load(ref, s)
        if a is None and s == "embd":
            a = load(ref, "node_822")
        b = load(ours, s)
        if a is None or b is None:
            continue
        if a.size != b.size:
            print("%-14s size differs: ref %d, ours %d" % (s, a.size, b.size))
            continue
        width = {"ffn_gelu": 4608, "embd": 2048}.get(s, 1152)
        a2, b2 = a.reshape(-1, width).astype(np.float64), b.reshape(-1, width).astype(np.float64)
        err = np.abs(a2 - b2)
        cos = float((a2 * b2).sum() / (np.linalg.norm(a2) * np.linalg.norm(b2)))
        tok_cos = (a2 * b2).sum(1) / (np.linalg.norm(a2, axis=1) * np.linalg.norm(b2, axis=1) + 1e-30)
        rel = float(np.sqrt((err ** 2).mean() / ((a2 ** 2).mean() + 1e-30)))
        rows.append(dict(stage=s, max_err=float(err.max()), max_val=float(np.abs(a2).max()), rel_rms=rel, cos=cos,
                         worst_token_cos=float(tok_cos.min())))
    print("%-14s %10s %10s %10s %12s %12s" % ("stage", "max err", "max |ref|", "rel RMS", "cosine", "worst token"))
    for r in rows:
        print("%-14s %10.3g %10.3g %10.3g %12.8f %12.8f" % (r["stage"], r["max_err"], r["max_val"], r["rel_rms"], r["cos"],
                                                          r["worst_token_cos"]))
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
