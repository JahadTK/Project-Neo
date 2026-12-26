// Project Neo: the GPU scratch of one model (gemm, matvec, hc).
//
// These buffers used to be file-scope globals, which is fine for one model in one process. Several cards in one process
// (docs/UNITY-PLAN.md) need one set per model: a global would put card 1's activations in card 0's VRAM, which does not
// crash, it returns wrong numbers. So each Model owns a Scratch, and the calling thread points at the model it serves.
//
// Thread-local is the right scope: a worker thread serves one card and one model at a time, and every entry point of the C
// API (neo_prefill, neo_step, neo_force) calls neo_set_device first, which sets it. Loading is serialised (api.cpp),
// so a model being constructed is the only one on its thread.
#pragma once
#include "matvec.h"

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace neo {

struct GTile;

struct Scratch {
    // two cards with several slots: a window's tokens may be computed next to other conversations', so only kernels whose result for a
    // token does not depend on how many are in the window (from 2 on; a single one never shares a step)
    bool exact = false;
    bool pair = false;  // this model runs on two cards
    // the recurrent layers' input matrix: set, the k_reduce that ends it also does what follows for its first C rows, the convolution
    // (gdn_conv) and the copy a later commit reads (px), and clears it
    struct Front {
        float *px = nullptr, *state = nullptr, *out = nullptr;
        const float* w = nullptr;
        int C = 0, rows = 0;  // rows: the window's tokens
        bool commit = false;
    } front;
    // two cards, a window (duo.h): set, the next k_reduce or shared-expert down kernel also sends its rows to the other card
    // (value | tag << 32) and clears it
    unsigned long long* mail = nullptr;
    unsigned mail_tag = 0;
    int mail_rows = 0;  // tokens of the window: a call with fewer leaves the mail alone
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
    bool xh_fresh = false;  // made by the kernel that computed xh_src (hc_mix, silu_mul): the next GEMM on it need not make it again
    // two cards, a prompt step: the mixed rows' own place in xh (from value `off` on), where they stay for all of a block's matrices.
    // Rows [a, b) of src are there, K values each
    struct Mixed {
        const float* src = nullptr;
        int K = 0, a = 0, b = 0;
        size_t off = 0;
    } mx;
    bool kq_dense = false;  // gemm(): a K-quant matrix that is no expert goes to k_gemmC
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

}  // namespace neo
