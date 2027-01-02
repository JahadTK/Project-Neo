// Project Neo: the experts of a short window on one card in one launch (exlow.cuh), apart from ops.cu because it takes long to compile
#include "ops.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "q8l.cuh"
#define NEO_NO_HC_LAUNCH
#include "hctail.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace neo {
namespace {
#include "xslice.cuh"
#include "xohole.cuh"
#include "exlow.cuh"
}  // namespace
bool experts_low(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st) {
    static const int on = env_int("NEO_EX_LOW", 3);  // windows up to this many tokens (0: three launches, as in 1.3); 4 would need more than the 48 KB of shared memory that a block can have
    Scratch& S = scratch();
    if (T > std::min(on, 3) || n_used != 8 || S.hct_nsm != XL_B || u.type != g.type || g.K != 2048 || g.M != XL_M || u.M != XL_M || d.K != 512 || d.M != 2048 || sd.type != T_Q8L || sd.K != 512 || sd.M != 2048)
        return false;
    constexpr size_t half = XL_WORDS / 2;
    auto known = [](int t) { return t == T_I3L8 || t == T_2SL || t == T_2XXL || t == T_2XSL || t == T_3XXL; };
    if (!known((int)g.type) || !known((int)d.type)) return false;
    if (!S.xo_hid) {
        S.xo_hid = (float*)gpu_alloc(XL_WORDS * 4 + 16, "experts' hidden values");
        CK(cudaMemsetAsync(S.xo_hid, 0xff, XL_WORDS * 4, st));
        CK(cudaMemsetAsync(S.xo_hid + XL_WORDS, 0, 16, st));
    }
    float *const h = S.xo_hid + S.xo_set * half, *const o = S.xo_hid + (1 - S.xo_set) * half;
    const int nold = S.xo_n[1 - S.xo_set] * 8 * XL_M;  // what the launch before wrote is cleared
    S.xo_n[S.xo_set] = T, S.xo_n[1 - S.xo_set] = 0;
    S.xo_set ^= 1;
    static thread_local unsigned count = 0;
    const unsigned tag = ++count;
    unsigned* const err = (unsigned*)(S.xo_hid + XL_WORDS);
#define XL(n) case n: k_ex_low<n><<<XL_B, XL_NW * 32, 0, st>>>((int)g.type, (int)d.type, g.d, u.d, g.row_bytes, d.d, d.row_bytes, x, ids, w, sd.d, sd.row_bytes, hs, sg, h, o, nold, y, tag, err); break;
    switch (T) { XL(1) XL(2) XL(3) }
#undef XL
    CK(cudaGetLastError());
#ifdef NEO_TIMING
    static const bool ts = getenv("NEO_XL_TS") != nullptr;
    if (ts) {
        static thread_local double a[6][2];
        static thread_local int n, nt, skip;
        unsigned long long hb[XL_B * 8], z = ~0ull;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(hb, xl_ts, sizeof(hb)));
        if (nt != T) nt = T, n = 0, skip = 400, memset(a, 0, sizeof(a));
        if (skip-- > 0) return true;
        for (int b = 0; b < XL_B; ++b) z = std::min(z, hb[b * 8]);
        for (int k = 0; k < 6; ++k) {
            double lo = 1e30, hi = 0;
            for (int b = 0; b < XL_B; ++b) lo = std::min(lo, (hb[b * 8 + k] - z) * 1e-3), hi = std::max(hi, (hb[b * 8 + k] - z) * 1e-3);
            a[k][0] += lo, a[k][1] += hi;
        }
        if (++n == 390) {
            static const char* nm[6] = {"start", "staged", "gate/up done", "shared done", "hidden there", "down done"};
            fprintf(stderr, "experts_low, %d tokens, us (first - last block):", T);
            for (int k = 0; k < 6; ++k) fprintf(stderr, " %s %.1f-%.1f", nm[k], a[k][0] / n, a[k][1] / n);
            fprintf(stderr, "%c", 10);
            memset(a, 0, sizeof(a)), n = 0;
        }
    }
#endif
    return true;
}
}  // namespace neo
