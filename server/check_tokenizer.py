#!/usr/bin/env python3
"""check_tokenizer.py MODEL.gguf TEXT IDS [...]: the server's tokenizer against llama.cpp's ids (ref_llama
--tokenize-only output) for each (text, ids) pair. Exit 1 on any difference."""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import solo_server as S  # noqa: E402

kv = S.read_gguf_kv(sys.argv[1])
tok, _, _ = S.build_tokenizer(kv)
bad = 0
for i in range(2, len(sys.argv), 2):
    text = open(sys.argv[i], encoding="utf-8", errors="surrogateescape").read()
    ref = [int(x) for x in open(sys.argv[i + 1]).read().split()]
    ours = tok.encode(text, add_special_tokens=False).ids
    same = ours == ref
    k = next((j for j in range(min(len(ours), len(ref))) if ours[j] != ref[j]), min(len(ours), len(ref)))
    print(f"{sys.argv[i]}: {len(ref)} ref tokens, {len(ours)} ours, {'identical' if same else f'first difference at {k}'}")
    bad += not same
sys.exit(1 if bad else 0)
