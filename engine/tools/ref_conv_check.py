#!/usr/bin/env python3
"""Check llama.cpp's patch convolution from its own dumped tensors (dump_tensors --names all).

    ref_conv_check.py LLAMA_CPP_DIR MMPROJ DUMP_DIR

ggml stores ne[0] fastest, so a tensor of ne [a, b] is the C array [b][a]. The conv's MUL_MAT gives ne [tokens, channels]:
channel-major, token fastest. Reading it as [tokens][channels] scrambles it, which is what made a uniform image look
"not constant over tokens".
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(sys.argv[1], "gguf-py"))
import gguf  # noqa: E402

mmproj, d = sys.argv[2], sys.argv[3]
r = gguf.GGUFReader(mmproj)
w = {t.name: t for t in r.tensors}


def tensor(name):
    t = w[name]
    a = np.asarray(t.data)
    return a.astype(np.float32).reshape([int(x) for x in reversed(t.shape)])


def dump(name, *shape):
    return np.fromfile(os.path.join(d, name + ".f32"), dtype=np.float32).reshape(shape)


W0 = tensor("v.patch_embd.weight").reshape(1152, -1)  # ne [16,16,3,1152] -> [1152][3*16*16]
W1 = tensor("v.patch_embd.weight.1").reshape(1152, -1)
# inp_raw is a graph input (a leaf), which the eval callback never sees: rebuild the --synth cb image instead
side = int(sys.argv[4]) if len(sys.argv) > 4 else 64
yy, xx = np.mgrid[0:side, 0:side]
raw = np.repeat((((xx // 8 + yy // 8) & 1).astype(np.float32))[None], 3, axis=0)  # [c][y][x]
P = side // 16
# our patch vector: k = (c*16 + ky)*16 + kx, patches in raster order
ours = raw.reshape(3, P, 16, P, 16).transpose(1, 3, 0, 2, 4).reshape(P * P, 768)
im2col = dump("node_0", P * P, 768)  # ne [768, OW, OH] -> [OH*OW][768]
print("im2col vs our patch vectors: max abs diff %.3g" % np.abs(im2col - ours).max())
n3 = dump("node_3", 1152, P * P)  # ne [tokens, 1152] -> [1152][tokens]
want0 = W0 @ ours.T
print("conv 0 (node_3, read [channel][token]) vs W0 @ patches: max abs diff %.3g (max %.3g)" % (np.abs(n3 - want0).max(), np.abs(want0).max()))
bad = dump("node_3", P * P, 1152)
print("conv 0 read the wrong way ([token][channel]): max abs diff %.3g" % np.abs(bad - want0.T).max())
n10 = dump("node_10", 1152, P * P)
print("conv 1 (node_10) vs W1 @ patches: max abs diff %.3g" % np.abs(n10 - W1 @ ours.T).max())
n14 = dump("node_14", 1152, P, P)  # ne [OW, OH, 1152]
print("sum (node_14) vs W0+W1: max abs diff %.3g" % np.abs(n14.reshape(1152, -1) - (want0 + W1 @ ours.T)).max())
