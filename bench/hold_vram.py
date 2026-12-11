#!/usr/bin/env python3
"""hold_vram.py LEAVE_MIB: occupy the visible GPU so that LEAVE_MIB stays free, until killed (for fallback.sh).
Uses the CUDA runtime in CUDA_HOME (default /usr/local/cuda-12.6)."""
import ctypes, os, sys, time
L = ctypes.CDLL(os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.6"), "lib64", "libcudart.so.12"))
f, t = ctypes.c_size_t(), ctypes.c_size_t()
assert L.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
n = f.value - (int(sys.argv[1]) << 20)
p = ctypes.c_void_p()
assert L.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)) == 0
L.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t))
print(f"holding {n >> 20} MiB, {f.value >> 20} MiB free of {t.value >> 20}", flush=True)
time.sleep(1e6)
