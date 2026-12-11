#!/usr/bin/env python3
"""sass_ctl.py SASSFILE FUNC [start end]: Pascal SASS with decoded control codes: stall, yield, write/read barrier, wait mask, reuse"""
import re, sys
txt = open(sys.argv[1]).read().split("Function : ")
body = next(t for t in txt if t.startswith(sys.argv[2]))
out = []; ctl = []; 
for l in body.splitlines():
    m = re.match(r"\s+/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*/\* (0x[0-9a-f]{16}) \*/", l)
    if not m:
        m2 = re.match(r"\s+/\* (0x[0-9a-f]{16}) \*/", l)
        if m2:
            w = int(m2.group(1), 16); ctl = [(w >> (21 * i)) & 0x1fffff for i in range(3)]
        continue
    if not ctl: continue
    c = ctl.pop(0)
    out.append((int(m.group(1), 16), m.group(2), c & 15, (c >> 4) & 1, (c >> 5) & 7, (c >> 8) & 7, (c >> 11) & 63, (c >> 17) & 15))
if len(sys.argv) > 4:
    a, b = int(sys.argv[3], 16), int(sys.argv[4], 16)
    cyc = 0
    for o in out:
        if a <= o[0] <= b:
            cyc += o[2]
            print(f"{o[0]:05x} {cyc:5d} st{o[2]:2d} {'  ' if o[3] else 'Y '} w{o[4] if o[4]<7 else '-'} r{o[5] if o[5]<7 else '-'} m{o[6]:06b} ru{o[7]:04b}  {o[1]}")
else:
    # loops: backward branches, with instruction mix and static cycles
    for i, o in enumerate(out):
        m = re.search(r"BRA 0x([0-9a-f]+)", o[1])
        if m and int(m.group(1), 16) < o[0]:
            a = int(m.group(1), 16); L = [x for x in out if a <= x[0] <= o[0]]
            mix = {}
            for x in L:
                k = re.sub(r"^\s*(\{|@?!?P\d|@\S+)\s*", "", x[1]).strip("{} ").split(" ")[0].rstrip(";")
                mix[k] = mix.get(k, 0) + 1
            print(f"loop {a:05x}-{o[0]:05x}: {len(L)} instrs, static cycles {sum(x[2] for x in L)}, dual {sum(x[2]==0 for x in L)}:", dict(sorted(mix.items(), key=lambda t: -t[1])))
