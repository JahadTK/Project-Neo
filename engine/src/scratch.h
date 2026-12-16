// Project Neo: the GPU scratch of one model (gemm, matvec, hc).
//
// These buffers used to be file-scope globals, which is fine for one model in one process. Several cards in one process
// (docs/UNITY-PLAN.md) need one set per model: a global would put card 1's activations in card 0's VRAM, which does not
// crash, it returns wrong numbers. So each Model owns a Scratch, and the calling thread points at the model it serves.
//
// Thread-local is the right scope: a worker thread serves one card and one model at a time, and every entry point of the C
// API (solo_prefill, solo_step, solo_force) calls solo_set_device first, which sets it. Loading is serialised (api.cpp),
// so a model being constructed is the only one on its thread.
#pragma once
#include "matvec.h"

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace solo {

struct GTile;

struct Scratch {
    // set by gpu_seal() when this model is complete: a further allocation on its card is a bug (mem.h)
    bool sealed = false;
    // gemm.cu: half2 prompt GEMM and the dense tile list
    __half* xh = nullptr;
    float* xsinv = nullptr;
    float* xs16 = nullptr;
    size_t xh_cap = 0;  // values
    // whose activations xh / xsinv / xs16 hold now (gemm_tiles' reuse): rows 0 .. xh_rows - 1 of xh_src, K values each;
    // xh_sums: xs16 too
    const float* xh_src = nullptr;
    int xh_K = 0, xh_rows = 0;
    bool xh_sums = false;
    GTile* dense_tiles = nullptr;
    int* dense_n = nullptr;
    int dense_cap = 0;
    float* kpart = nullptr;  // split-K sums of the prompt GEMM, owned here
    // gemm_init may be given a buffer the model already owns (pend_x); it is used instead of kpart and is not freed here
    float* kpart_borrowed = nullptr;
    // matvec.cu: decode scratch
    half* mv_xh = nullptr;
    float* mv_xaux = nullptr;
    half* mv_xhl = nullptr;
    float* mv_xauxl = nullptr;
    float* part = nullptr;  // split-K sums of decode
    size_t part_n = 0;
    int* cnt = nullptr;  // split-K arrival counters
    // ops.cu: hc tail
    float* hct_part = nullptr;
    unsigned long long* hct_bar = nullptr;
    int hct_nsm = 0;
};

// The scratch of the model this thread serves. Null before any model is activated on this thread.
Scratch* current_scratch();
void set_current_scratch(Scratch* s);
// The same, for code that must have one: throws rather than dereference null.
Scratch& scratch();

}  // namespace solo
