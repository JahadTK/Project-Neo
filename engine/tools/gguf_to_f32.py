#!/usr/bin/env python3
"""Write a copy of a GGUF file with every F16 and BF16 tensor widened to F32 (exact). Metadata is copied byte for byte.

    gguf_to_f32.py IN.gguf OUT.gguf

Used to give llama.cpp's CPU encoder fp32 weights, so its matmuls run in fp32 too and our encoder can be checked
against it to rounding, without the reference rounding activations to 16 bits.
"""
import struct
import sys

import numpy as np

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = np.memmap(src, dtype=np.uint8, mode="r")
    buf = memoryview(data)
    p = 0

    def take(n):
        nonlocal p
        b = bytes(buf[p:p + n])
        p += n
        return b

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def skip_value(t):
        nonlocal p
        if t == 8:
            n = u64()  # read first: `p += u64()` would add to the old p
            p += n
        elif t == 9:
            it, n = u32(), u64()
            for _ in range(n):
                skip_value(it)
        else:
            p += SIZES[t]

    magic, version = take(4), u32()
    assert magic == b"GGUF" and version == 3, "only GGUF v3"
    n_t, n_kv = u64(), u64()
    kv_start = p
    align = 32
    for _ in range(n_kv):
        key = take(u64()).decode()
        t = u32()
        if key == "general.alignment" and t == 4:
            align = struct.unpack("<I", bytes(buf[p:p + 4]))[0]
        skip_value(t)
    kv_bytes = bytes(buf[kv_start:p])
    tensors = []
    for _ in range(n_t):
        name = take(u64())
        nd = u32()
        dims = [u64() for _ in range(nd)]
        t = u32()
        off = u64()
        tensors.append((name, dims, t, off))
    data0 = (p + align - 1) // align * align
    out = []
    o = 0
    for name, dims, t, off in tensors:
        n = int(np.prod(dims))
        nt = 0 if t in (1, 30) else t
        size = n * 4 if nt == 0 else None
        if size is None:
            raise SystemExit("tensor %s has type %d, which this tool does not copy" % (name.decode(), t))
        out.append((name, dims, t, nt, off, n, o))
        o = (o + size + align - 1) // align * align
    with open(dst, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, n_t, n_kv) + kv_bytes)
        for name, dims, t, nt, off, n, oo in out:
            f.write(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(dims)))
            f.write(b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", nt, oo))
        f.write(b"\0" * ((f.tell() + align - 1) // align * align - f.tell()))
        base = f.tell()
        for name, dims, t, nt, off, n, oo in out:
            f.write(b"\0" * (base + oo - f.tell()))
            raw = data[data0 + off:data0 + off + n * (4 if t == 0 else 2)]
            if t == 0:
                v = np.frombuffer(raw, dtype=np.float32)
            elif t == 1:
                v = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:  # BF16: the top half of an fp32
                v = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            f.write(v.tobytes())
    print("wrote %s: %d tensors" % (dst, n_t))


if __name__ == "__main__":
    main()
