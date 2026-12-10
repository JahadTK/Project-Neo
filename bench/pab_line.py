#!/usr/bin/env python3
"""pab_line.py RESULT.json: one line 'target:prompt/decode ...' from ctx_speed.py output."""
import json, sys

print(" ".join(f"{r['target']}:{r['prompt_tok_s']}/{r['decode_tok_s']}" for r in json.load(open(sys.argv[1]))))
