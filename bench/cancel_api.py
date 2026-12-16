#!/usr/bin/env python3
"""cancel_api.py LIB MODEL TOKENS N: neo_cancel and neo_progress through the C API. A read of N tokens is cancelled after ~3 s, the same prompt
sent again (it must continue where it stopped), then read from scratch after another sequence: the next 100 greedy tokens must match."""
import ctypes, sys, threading, time
L = ctypes.CDLL(sys.argv[1]); ids = [int(x) for x in open(sys.argv[3])][:int(sys.argv[4])]
L.neo_open.restype = ctypes.c_void_p; L.neo_open.argtypes = [ctypes.c_char_p] + [ctypes.c_int] * 4
P = ctypes.POINTER(ctypes.c_int)
L.neo_prefill.argtypes = [ctypes.c_void_p, P, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong, P]
L.neo_step.argtypes = [ctypes.c_void_p, P, ctypes.c_int]
L.neo_cancel.argtypes = [ctypes.c_void_p, ctypes.c_int]
L.neo_progress.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
h = L.neo_open(sys.argv[2].encode(), 65536, 0, 1, 1)
assert h


def read(p):
    a = (ctypes.c_int * len(p))(*p); n = ctypes.c_int(0)
    t = L.neo_prefill(h, a, len(p), 0.0, 0, 1.0, 0.0, 1, ctypes.byref(n))
    return t, n.value


def write(first):
    o = (ctypes.c_int * 64)(); out = [first]
    while len(out) < 100:
        out += o[:L.neo_step(h, o, 64)]
    return out[:100]


r = {}
th = threading.Thread(target=lambda: r.update(x=read(ids)))
th.start()
s = (ctypes.c_long * 2)()
for _ in range(6):
    time.sleep(0.5)
    L.neo_progress(h, s)
    print("progress", s[0], "of", s[1])
L.neo_cancel(h, 1); t0 = time.time(); th.join()
L.neo_progress(h, s)
print("cancelled:", r["x"][0], f"after {time.time() - t0:.2f} s, {s[0]} tokens in place")
L.neo_cancel(h, 0)
t, n = read(ids); a = write(t)
print("again: read", n, "of", len(ids))
read(ids[500:600])
t, n = read(ids); b = write(t)
print("from scratch: read", n, "->", "identical" if a == b else "DIFFERENT")
