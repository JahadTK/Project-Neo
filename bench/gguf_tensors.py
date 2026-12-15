#!/usr/bin/env python3
"""The tensors of a GGUF file: name, type, shape and bytes (from the offsets), as CSV. Standard library only.

    python3 bench/gguf_tensors.py MODEL.gguf > tensors.csv

Used by bench/step_report.py to count the weight bytes a forward step reads."""
import struct
import sys


def main(path):
    f = open(path, "rb")

    def rd(fmt):
        n = struct.calcsize(fmt)
        return struct.unpack("<" + fmt, f.read(n))

    def rstr():
        (n,) = rd("Q")
        return f.read(n).decode("utf-8", "replace")

    def skip(t):
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == 8:
            rstr()
        elif t == 9:
            (et,) = rd("I")
            (n,) = rd("Q")
            if et in sizes:
                f.seek(n * sizes[et], 1)
            else:
                for _ in range(n):
                    skip(et)
        else:
            f.seek(sizes[t], 1)

    magic, version = f.read(4), rd("I")[0]
    if magic != b"GGUF":
        sys.exit("not a GGUF file")
    (nt,) = rd("Q")
    (nkv,) = rd("Q")
    align = 32
    for _ in range(nkv):
        k = rstr()
        (t,) = rd("I")
        if k == "general.alignment" and t == 4:
            (align,) = rd("I")
        else:
            skip(t)
    infos = []
    for _ in range(nt):
        name = rstr()
        (nd,) = rd("I")
        dims = rd("Q" * nd)
        (typ,) = rd("I")
        (off,) = rd("Q")
        infos.append([name, typ, dims, off])
    data0 = (f.tell() + align - 1) // align * align
    f.seek(0, 2)
    end = f.tell()
    infos.sort(key=lambda x: x[3])
    print("name,type,shape,bytes")
    for i, (name, typ, dims, off) in enumerate(infos):
        nxt = infos[i + 1][3] if i + 1 < len(infos) else end - data0
        print(f"{name},{typ},{'x'.join(map(str, dims))},{nxt - off}")


if __name__ == "__main__":
    main(sys.argv[1])
