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
#include <vector>
#include "matvec.h"

#include <cstddef>
#include <unordered_map>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace neo {

struct GTile;

struct Scratch {
    // two cards with several slots: a window's tokens may be computed next to other conversations', so only kernels whose result for a
    // token does not depend on how many are in the window (from 2 on; a single one never shares a step)
    bool exact = false;
    bool fast = false;  // every layer has the formats of the joined launches (Model::fast_model)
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
    unsigned long long* hct_words = nullptr;  // hcslice2.cuh
    // two cards, a short window: set, the mixer (k_mix) also does the matrix behind it and `front`, in the same launch, and says so
    struct Join {
        const uint8_t* W[3] = {};  // up to three matrices of 2,048 columns, m rows each
        size_t rb = 0;
        int m[3] = {};
        float* y[3] = {};  // m values a token
        bool done = false;
        int type = 0;  // a lane-sliced format: one card (mixj.cu)
    } join;
    struct RouteJoin {  // what the mixer before the experts is asked to do as well (route.cuh's work); done: it did
        const uint8_t *wr = nullptr, *Wg = nullptr, *Wu = nullptr;
        size_t rb = 0;
        float *h = nullptr, *sg = nullptr, *w = nullptr;
        int* ids = nullptr;
        bool done = false;
        int he = 256;  // rows of the shared expert's gate
    } rjoin;
    static constexpr size_t ROUTER16 = (size_t)257 * 2048 * 2;
    uint8_t* router16_buf = nullptr;  // room for router16_n layers' (Model sets the number, counts the room)
    int router16_n = 0;
    std::unordered_map<const void*, uint8_t*> router16;  // a layer's scalar gate and router rows as bf16, by the router's address (null: they are not bf16)
    float* mxj_words = nullptr;  // mix.cuh: two buffers for the mixed rows, in turn
    int mxj_set = 0, mxj_rows[2] = {};
    unsigned mxf_tag = 0;  // mix_fresh
    float* mxz = nullptr;  // rows of zeros, for a mixer with nothing to add
    bool many = false;  // several conversations may share a step: what a token gets must not depend on the step's size
    unsigned* link_err = nullptr;  // two linked cards: where this one's launches report a wait given up (DuoLink::err)
    unsigned long long* rt_words = nullptr;  // k_route: the router's scores; behind them its error word
    unsigned rt_tag = 0;
    uint8_t* pick_mem = nullptr;  // idx_pick: words, counters, the list
    unsigned pick_tag = 0, *pick_err = nullptr;
    float* rope_tab = nullptr;  // rope_rows: cosines and sines of text positions, a ring; rope_have: which position a row is of
    std::vector<int> rope_have;
    unsigned long long* atp_words = nullptr;  // k_att_pre: the index keys of a window, value | launch << 32; behind them its error word
    unsigned atp_tag = 0;
    unsigned long long* hcw_words = nullptr;  // hcwhole.cuh
    unsigned long long* gdn_words = nullptr;  // k_gdn_out
    unsigned gdn_tag = 0;  // the number of the launch that wrote them
    float* xo_hid = nullptr;                  // k_ex_one: two sets of hidden values, behind them a word for waits given up
    int xo_set = 0;
    float* rec1_hid = nullptr;  // k_rec1: two sets of the heads' outputs, behind them a word for waits given up
    bool ls_mix = false;  // two cards, a file whose recurrent layers are lane-sliced: every mixer of a short step through mix_one, one kernel's code and not two
    int rec1_set = 0, rec1_n[2] = {};
    int xo_n[2] = {};  // tokens of the launch that filled each half
    unsigned long long* hct_bar = nullptr;
    int hct_nsm = 0;
};

// The scratch of the model this thread serves. Null before any model is activated on this thread.
Scratch* current_scratch();
void set_current_scratch(Scratch* s);
// The same, for code that must have one: throws rather than dereference null.
Scratch& scratch();

// NEO_SLOTS_FAST: several slots on two linked cards use the joined launches of single conversations, in forms whose results for a token do not depend on the others (mix.cuh, exone.cuh)
bool fast_exact();

}  // namespace neo
