// Project Neo: all experts of a short window in one launch, two linked cards, the small formats (IQ2 / IQ3): what k_ex_one (exone.cuh) is for the K-quants. It stands in for k_hk_gu, k_hk_dn,
// k_sw_dn256 and the sending of the rows. One block an SM, 20 warps, as k_ex_low (exlow.cuh) on one card:
//   gate, up   a warp takes a row of both matrices of one of the tokens' experts, the next one asked for before the one it has is multiplied
//   down       a block serves one token (number b % NT): some of its 2,048 rows, all eight experts of a row on a warp, four lanes each; the shared expert's rows fill the wait
// One kernel for all formats, and the products of each stand in it once: a launch for each pair of formats took 23 us for the pair that most layers have and 35 for the others, whose code the card
// (128 KB at hand) had to fetch anew
// The hidden values pass through a buffer full of a pattern that no result has (XO_HOLE), two in turn. The products are halfk.cuh's
#include "ops.h"
#include "mem.h"
#include "scratch.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "q8l.cuh"
#define NEO_NO_HC_LAUNCH
#include "hctail.cuh"
#include "mailput.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace neo {
namespace {
#include "xslice.cuh"
#include "xohole.cuh"
#include "kwat.cuh"
#include "hkslice.cuh"
constexpr int XH_NW = 20, XH_B = 56, XH_T = 4, XH_R = 160;
constexpr size_t XH_WORDS = (size_t)2 * 8 * 8 * HK_M;  // k_ex_one's, which the draft layer uses in turn
#ifdef NEO_TIMING
__device__ unsigned long long xh_ts[XH_B * 8];
__device__ __forceinline__ void xh_stamp(int k) {
    if (threadIdx.x) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    xh_ts[blockIdx.x * 8 + k] = t;
}
#else
__device__ __forceinline__ void xh_stamp(int) {}
#endif
constexpr int XH_GW = hk_gw<T_2SL>();  // the largest table
static_assert(XH_GW >= hk_gw<T_I3L8>() && XH_GW >= hk_gw<T_2XXL>() && XH_GW >= hk_gw<T_2XSL>() && XH_GW >= hk_gw<T_3XXL>(), "tables");
template <class F>
__device__ __forceinline__ void xh_type(int t, F f) {
    if (t == T_I3L8) f(std::integral_constant<int, T_I3L8>());
    else if (t == T_2SL) f(std::integral_constant<int, T_2SL>());
    else if (t == T_2XXL) f(std::integral_constant<int, T_2XXL>());
    else if (t == T_2XSL) f(std::integral_constant<int, T_2XSL>());
    else f(std::integral_constant<int, T_3XXL>());
}
template <int NT>
__global__ void __launch_bounds__(XH_NW * 32, 1)
    k_ex_half(int tg, int td, const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Wd, const float* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ w,
              const uint8_t* __restrict__ Ws, size_t rbs, const float* __restrict__ hs, const float* __restrict__ sg, float* hid, float* old, int nold, float* __restrict__ y, unsigned long long* mail, unsigned tag,
              unsigned* err) {
    constexpr int M = 2048;
    __shared__ __align__(16) uint4 xs[NT][256], xd[1][256];
    __shared__ __align__(16) uint32_t gt[2][XH_GW];  // gate and up's, down's (the same one where the formats are the same)
    __shared__ uint2 sm[2][256];
    __shared__ __align__(16) float4 hh[1][64];
    __shared__ float xi[NT][8], xe[1][8], val[XH_R];
    __shared__ int id[NT * 8];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = blockIdx.x, me = b % NT, own = tg != td;
    xh_stamp(0);
    // ---- what everything needs, asked for at once: a warp 256 activations
    constexpr int NL = (NT * 8 + XH_NW - 1) / XH_NW;
    float4 v[NL][2];
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int u = wi + k * XH_NW;
        v[k][0] = ldf4_if((const float4*)(x + 256 * u + 8 * lane), u < NT * 8), v[k][1] = ldf4_if((const float4*)(x + 256 * u + 8 * lane) + 1, u < NT * 8);
    }
    const int e = xo_ldif(ids + tid, tid < NT * 8);
    const float4 hv = ldf4_if((const float4*)(hs + (size_t)me * HK_M) + tid, tid < 64);
#pragma unroll 1
    for (int q = 0; q <= own; ++q) xh_type(q ? td : tg, [&](auto t) { hk_tables<decltype(t)::value>(gt[q], sm[q]); });
    if (tid < NT * 8) id[tid] = e;
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int q = wi + k * XH_NW;
        if (q < NT * 8) hk_stage_v(v[k][0], v[k][1], lane, q >> 3, q & 7, xs, xi);
    }
    if (tid < 64) hh[0][16 * (tid & 3) + (tid >> 2)] = hv;
    __syncthreads();
    xh_stamp(1);
    // ---- gate and up in turns; the next row is asked for before the one that is there is multiplied
    xh_type(tg, [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const int N = NT * 8 * HK_M, step = XH_NW * XH_B;
        typename HkRaw<T>::type rw;
        int at = wi * XH_B + b;
        auto ask = [&](const uint8_t* W, int i) { hk_load_gu<T>(W + (size_t)(uint32_t)(id[i >> 8] * HK_M + (i & 255)) * hk_rb<T>(), lane, rw); };
        ask(Wg, at);
        float gate = 0.f;
#pragma unroll 1
        for (int u = 0; at < N; u ^= 1) {
            const auto cur = rw;
            const int a = at, t = a >> 11, next = at + step;
            if (u) at = next;
            ask(u ? Wg : Wu, at < N ? at : a);  // without a branch, at which the compiler would wait for what is on its way; behind the last one its own row again
            float p[1];
            hk_slice<T, 1>(cur, gt[0], sm[0], 8 * lane, reinterpret_cast<const uint4(&)[1][256]>(xs[t]), reinterpret_cast<const float(&)[1][8]>(xi[t]), p);
            const float z = xo_sum(p[0]);
            if (u && !lane) hid[a] = __fmul_rn(hct::silq_<true>(gate), z);
            gate = z;
        }
    });
    xh_stamp(2);
    // ---- down: the shared expert's rows, then the hidden values
    const int nb = (XH_B - me + NT - 1) / NT, ib = b / NT, r0 = ib * M / nb, nr = (ib + 1) * M / nb - r0, sl = lane >> 2, hf = lane >> 4;
    const float wt = __ldcg(w + me * 8 + sl), sgate = hct::sigq_<true>(__ldcg(sg + me));
#pragma unroll 1
    for (int r = 2 * wi; r < nr; r += 2 * XH_NW) {  // two rows a warp
        Q8Lw q;
        const bool is = r + hf < nr;
        q8l_load256(Ws + (size_t)(r0 + r + hf) * rbs, lane, q, is);
        float a[1] = {0.f};
        sw_dot<1, 1>(q, hh, lane & 15, 16, a);
        const float s = sw_sum<1, 8>(a, lane);
        if (!(lane & 15) && is) val[r + hf] = __fmul_rn(s, sgate);
    }
    xh_stamp(3);
    if (wi < 8) {
        const float* const hp = hid + me * 8 * HK_M + 256 * wi + 8 * lane;
        const uint4 h0 = xo_vol4(hp), h1 = xo_vol4(hp + 4);
        const float4 f0 = xo_get(hp, h0, tag, err), f1 = xo_get(hp + 4, h1, tag, err);
        hk_stage_v(f0, f1, lane, 0, wi, xd, xe);
    }
    xh_type(td, [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        typename HkRaw<T>::type rw;
        const uint8_t* const W = Wd + ((size_t)id[me * 8 + sl] * M + r0) * h_rb<T>();
        auto ask = [&](int r) { hk_load_dn<T>(W + (size_t)(uint32_t)r * h_rb<T>(), lane & 3, rw); };
        ask(min(wi, nr - 1));
        __syncthreads();  // the activations
        xh_stamp(4);
#pragma unroll 1
        for (int r = wi; r < nr; r += XH_NW) {
            const auto cur = rw;
            ask(r + XH_NW < nr ? r + XH_NW : r);
            float a[1];
            hk_slice<T, 1>(cur, gt[own], sm[own], 8 * lane, xd, xe, a);
            const float s = xo_sum(__fmul_rn(a[0], wt));
            if (!lane) val[r] = __fadd_rn(val[r], s);
        }
    });
    __syncthreads();
    xh_stamp(5);
    if (tid < nr) {
        const size_t i = (size_t)me * M + r0 + tid;
        y[i] = val[tid];
        if (mail) mail_put(mail, i, val[tid], tag);
    }
    for (int i = b * XH_NW * 32 + tid; i < nold; i += XH_B * XH_NW * 32) ((uint32_t*)old)[i] = XO_HOLE;
}
}  // namespace
bool experts_half(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st) {
    static const int on = env_int("NEO_EX_HALF", XH_T);  // windows up to this many tokens (0: three launches and the sending, as in 1.3)
    Scratch& S = scratch();
    if (T > std::min(on, XH_T) || n_used != 8 || S.exact || S.hct_nsm != XH_B || u.type != g.type || g.K != 2048 || g.M != HK_M || u.M != HK_M || d.K != 256 || d.M != 2048 || sd.type != T_Q8L || sd.K != 256 || sd.M != 2048)
        return false;
    constexpr size_t half = XH_WORDS / 2;
    const int dt = (int)d.type - T_HALF;
    auto known = [](int t) { return t == T_I3L8 || t == T_2SL || t == T_2XXL || t == T_2XSL || t == T_3XXL; };
    if (!known((int)g.type) || !known(dt)) return false;
    if (!S.xo_hid) {
        S.xo_hid = (float*)gpu_alloc(XH_WORDS * 4 + 16, "experts' hidden values");
        CK(cudaMemsetAsync(S.xo_hid, 0xff, XH_WORDS * 4, st));
        CK(cudaMemsetAsync(S.xo_hid + XH_WORDS, 0, 16, st));
    }
    float *const h = S.xo_hid + S.xo_set * half, *const o = S.xo_hid + (1 - S.xo_set) * half;
    const int nold = S.xo_n[1 - S.xo_set] * 8 * HK_M;  // what the launch before wrote is cleared
    S.xo_n[S.xo_set] = T, S.xo_n[1 - S.xo_set] = 0;
    S.xo_set ^= 1;
    static thread_local unsigned count = 0;
    const unsigned tag = S.mail ? S.mail_tag : ++count;
    unsigned* const err = (unsigned*)(S.xo_hid + XH_WORDS);
#define XH(n) case n: k_ex_half<n><<<XH_B, XH_NW * 32, 0, st>>>((int)g.type, dt, g.d, u.d, d.d, x, ids, w, sd.d, sd.row_bytes, hs, sg, h, o, nold, y, S.mail, tag, err); break;
    switch (T) { XH(1) XH(2) XH(3) XH(4) }
#undef XH
    S.mail = nullptr;
    CK(cudaGetLastError());
#ifdef NEO_TIMING
    static const bool ts = getenv("NEO_XL_TS") != nullptr;
    static thread_local int calls = 0;
    if (ts && ++calls % 97 == 0) {
        static thread_local unsigned long long hb[XH_B * 8];
        unsigned long long z = ~0ull;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(hb, xh_ts, sizeof(hb)));
        for (int b = 0; b < XH_B; ++b) z = std::min(z, hb[b * 8]);
        static const char* nm[6] = {"start", "staged", "gate/up", "shared", "hidden", "down"};
        char line[300];
        int at = snprintf(line, sizeof line, "exhalf %d/%d, %d tokens, us:", (int)g.type, dt, T);
        for (int k = 0; k < 6; ++k) {
            double lo = 1e30, hi = 0;
            for (int b = 0; b < XH_B; ++b) lo = std::min(lo, (hb[b * 8 + k] - z) * 1e-3), hi = std::max(hi, (hb[b * 8 + k] - z) * 1e-3);
            at += snprintf(line + at, sizeof line - at, " %s %.1f-%.1f", nm[k], lo, hi);
        }
        fprintf(stderr, "%s%c", line, 10);
    }
#endif
    return true;
}
}  // namespace neo
