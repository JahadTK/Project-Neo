// Project Neo: k_mix with a lane-sliced matrix behind it (mixls.cuh), one card; apart from ops.cu because it takes long to compile
#ifdef NEO_TIMING
#define WH_STAMPS
#endif
#include "mailput.cuh"
#include "ops.h"
#include "duo.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "q8l.cuh"
#define NEO_NO_HC_LAUNCH
#include "hctail.cuh"
#include "hctail2.cuh"
#include "hcslice2.cuh"
#include "mix.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace neo {
// The buffers are hc_tail's (ops.cu), which calls this. mail: rows of zeros, err behind them. What S.rjoin and S.join ask for is done in the same launch. false: not done
bool mix_one(const DW& di, const DW& up, float* res, const float* out, const float* inject_in, const float* nw, float* mixed, float* inject_out, int T, float eps, const float* mail, unsigned* err, cudaStream_t st, unsigned mtag, float* old4, const float* zeros) {
    static const int on = env_int("NEO_ONE_JOIN", 4);  // windows up to this many tokens with a recurrent layer's matrix (0: two launches)
    if (T > 4) return false;
    Scratch& S = scratch();
    auto& o = S.join;
    const bool q8 = o.type == T_Q8L;  // all three matrices in 8 bits, one behind the other
    const int rows = q8 ? o.m[0] + o.m[1] + o.m[2] : o.m[0];
    const bool ls = !S.rjoin.wr && o.type && T <= on && rows >= 2 * hct::NWARP * 56 && rows <= 224 * 56 && rows % 8 == 0 && (q8 || o.m[1] + o.m[2] <= hct::NWARP * 56) && (q8 || o.type == T_Q4L || o.type == T_Q5L || o.type == T_I4L);
    hct::MixJoin jn;
    if (ls || S.rjoin.wr) {
        if (!S.mxj_words) {
            S.mxj_words = (float*)gpu_alloc(2 * hct::MXJ_SET * 4, "hc scratch");
            CK(cudaMemsetAsync(S.mxj_words, 0xff, 2 * hct::MXJ_SET * 4, st));
        }
        if (const auto& f = S.front; ls && f.w) jn.C = f.C, jn.commit = f.commit, jn.px = f.px, jn.state = f.state, jn.out = f.out, jn.w = f.w;
        if (ls) jn.W = o.W[0], jn.lt = o.type, jn.rb = o.rb, jn.nr = rows, jn.ldy = o.m[0], jn.y = o.y[0], jn.W1 = o.W[1], jn.W2 = o.W[2], jn.n1 = o.m[1], jn.n2 = o.m[2], jn.y1 = o.y[1], jn.y2 = o.y[2], o.done = true;
        else {
            auto& q = S.rjoin;
            route_words(S, st);
            jn.wr = q.wr, jn.Wg = q.Wg, jn.Wu = q.Wu, jn.rbg = q.rb, jn.he = q.he, jn.h = q.h, jn.sg = q.sg, jn.ew = q.w, jn.ids = q.ids, jn.words = S.rt_words, jn.rtag = S.rt_tag;
            q.done = true;
        }
        const int now = S.mxj_set;
        jn.mx = S.mxj_words + now * hct::MXJ_SET, jn.old = S.mxj_words + (1 - now) * hct::MXJ_SET, jn.before = S.mxj_rows[1 - now];
        S.mxj_rows[now] = hct::mx_fill(T, false), S.mxj_rows[1 - now] = 0, S.mxj_set = 1 - now;
    }
    jn.old4 = old4;
    if (zeros) jn.f0 = res, jn.f1 = zeros;
    const unsigned tag = mtag ? mtag : 0x80000000u | ++S.mxf_tag;
#define ML(n) case n: hct::k_mix<n, false, 1><<<56, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, out, inject_in, nw, S.hcw_words, mixed, inject_out, (int)di.M, eps, (const unsigned long long*)mail, tag, err, jn); break;
    switch (T) { ML(1) ML(2) ML(3) ML(4) }
#undef ML
    CK(cudaGetLastError());
#ifdef WH_STAMPS
    static const bool ts = getenv("NEO_XL_TS") != nullptr;
    static thread_local int calls[128] = {};
    if (ts && ls && ++calls[o.type] % 64 == 0) {  // one launch
        static unsigned long long h[64][56][8];
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(h, hct::mx_ts, sizeof(h)));
        auto& l = h[tag & 63];
        unsigned long long z = ~0ull;
        for (auto& b : l) z = std::min(z, b[0]);
        static const char* nm[8] = {"start", "added", "normed", "down", "rows wanted", "rows there", "first warp done", "all done"};
        fprintf(stderr, "mix_ls, type %d, %d tokens, us:", o.type, T);
        for (int k = 0; k < 8; ++k) {
            double a = 1e30, c = 0;
            for (auto& b : l) a = std::min(a, (b[k] - z) * 1e-3), c = std::max(c, (b[k] - z) * 1e-3);
            fprintf(stderr, " %s %.1f-%.1f", nm[k], a, c);
        }
        fprintf(stderr, "%c", 10);
    }
#endif
    return true;
}
// one card's draft layer: mix_fresh (ops.cu) with all rows of its queries, keys and values
bool mix_one_fresh(const DW& di, const DW& up, float* res, const float* inject, const float* nw, float* mixed, int T, float eps, unsigned* err, const hct::MixJoin& jn, cudaStream_t st) {
    Scratch& S = scratch();
    const unsigned tag = 0x80000000u | ++S.mxf_tag;
#define MF(n) case n: hct::k_mix<n, false, 2><<<56, hct::NTHR, 0, st>>>(di.d, di.row_bytes, up.d, up.row_bytes, res, nullptr, inject, nw, S.hcw_words, mixed, (float*)inject, (int)di.M, eps, nullptr, tag, err, jn); break;
    switch (T) { MF(1) MF(2) MF(3) MF(4) }
#undef MF
    CK(cudaGetLastError());
    return true;
}
}  // namespace neo
