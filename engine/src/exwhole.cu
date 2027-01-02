// Project Neo: all experts of a short window in one launch, one card, whole experts in Q4_K, Q5_K and Q6_K as the file has them (UD-Q4_K_XL, whose experts are streamed). What k_ex_low
// (exlow.cuh) is for the small formats: it stands in for k_moe_gate_up, k_moe_down and the shared expert's down. One block an SM, 20 warps, one kernel for all formats:
//   gate, up   a warp takes a row of one of the tokens' experts, gate and up in turns, the next one asked for before the one it has is multiplied
//   down       a block serves one token (number b % NT): some of its 2,048 rows, four experts of a row on a warp; the shared expert's rows fill the wait for the hidden values
// The hidden values pass through a buffer full of a pattern that no result has (XO_HOLE), two in turn. The products are kq.cuh's: fp32, quants as denormals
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
#include <type_traits>

namespace neo {
namespace {
#include "xohole.cuh"
#include "kqslice.cuh"
constexpr int XW_NW = 20, XW_B = 56, XW_T = 4, XW_M = 512, XW_R = (2048 + XW_B / XW_T - 1) / (XW_B / XW_T) + 1;
constexpr size_t XW_WORDS = (size_t)2 * XW_T * 8 * XW_M;  // k_ex_low's
// A row of a down matrix in Q6_K has 420 bytes, so a block of it may begin at two bytes past a word: the words around it, put together when they are needed
template <int T> struct XwRaw {
    KqRaw<T> r;
    __device__ __forceinline__ void load(const uint8_t* b, int g) { kq_load<T>(b, g, r); }
    __device__ __forceinline__ const KqRaw<T>& get() const { return r; }
};
template <> struct XwRaw<T_Q6_K> {
    uint32_t q[17], h[9], s, d, at;
    __device__ __forceinline__ void load(const uint8_t* b, int g) {
        at = ((uint32_t)(uintptr_t)b & 2u) << 3;
        const uint8_t* const p = b - (at >> 3);
#pragma unroll
        for (int k = 0; k < 17; ++k) q[k] = ls_ldcg((const uint32_t*)(p + 64 * (g >> 1)) + k);
#pragma unroll
        for (int k = 0; k < 9; ++k) h[k] = ls_ldcg((const uint32_t*)(p + 128 + 32 * (g >> 1)) + k);
        s = ls_ldcg16((const uint16_t*)(b + 192) + 2 * g) | ls_ldcg16((const uint16_t*)(b + 192) + 2 * g + 1) << 16;
        d = ls_ldcg16((const uint16_t*)(b + 208));
    }
    __device__ __forceinline__ KqRaw<T_Q6_K> get() const {
        KqRaw<T_Q6_K> r;
        auto w = [&](const uint32_t* a) { return make_uint4(__funnelshift_r(a[0], a[1], at), __funnelshift_r(a[1], a[2], at), __funnelshift_r(a[2], a[3], at), __funnelshift_r(a[3], a[4], at)); };
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = w(q + 4 * k);
#pragma unroll
        for (int k = 0; k < 2; ++k) r.h[k] = w(h + 4 * k);
        r.s.x = s, r.s.y = d;
        return r;
    }
};
template <class F>
__device__ __forceinline__ void xw_gu(int t, F f) {
    if (t == T_Q4_K) f(std::integral_constant<int, T_Q4_K>());
    else f(std::integral_constant<int, T_Q5_K>());
}
template <class F>
__device__ __forceinline__ void xw_dn(int t, F f) {
    if (t == T_Q5_K) f(std::integral_constant<int, T_Q5_K>());
    else f(std::integral_constant<int, T_Q6_K>());
}
// a warp's 32 x 4 activations times 2^100, or 2^40 where one of them is 2^22 or more; the way back (kq_stage)
__device__ __forceinline__ float xw_scale(float4& v) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool big = mx >= 0x1p22f;
    const float sc = big ? 0x1p40f : 0x1p100f;
    v.x *= sc, v.y *= sc, v.z *= sc, v.w *= sc;
    return big ? 0x1p109f : 0x1p49f;
}
#ifdef NEO_TIMING
__device__ unsigned long long xw_ts[XW_B * 8];
__device__ __forceinline__ void xw_stamp(int k) {
    if (threadIdx.x) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    xw_ts[blockIdx.x * 8 + k] = t;
}
#else
__device__ __forceinline__ void xw_stamp(int) {}
#endif
// a lane's sums over the groups that share a scale, in the products' measure
template <int T, class XF>
__device__ __forceinline__ void xw_sums(XF xv, float (&sx)[kq_ng<T>()]) {
    constexpr int NG = kq_ng<T>();
#pragma unroll
    for (int k = 0; k < NG; ++k) {
        float a = 0.f;
#pragma unroll
        for (int j = k * (16 / NG); j < (k + 1) * (16 / NG); ++j) {
            const float4 v = xv(j);
            a += (v.x + v.y) + (v.z + v.w);
        }
        sx[k] = (a * 0x1p-100f) * 0x1p-49f;
    }
}
template <int NT>
__global__ void __launch_bounds__(XW_NW * 32, 1)
    k_ex_whole(int tg, int td, const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, size_t rbg, const uint8_t* __restrict__ Wd, size_t rbd, const float* __restrict__ x, const int* __restrict__ ids,
               const float* __restrict__ w, const uint8_t* __restrict__ Ws, size_t rbs, const float* __restrict__ hs, const float* __restrict__ sg, float* hid, float* old, int nold, float* __restrict__ y,
               unsigned tag, unsigned* err) {
    constexpr int M = 2048, NX = NT * 512 > 1024 ? NT * 512 : 1024;
    __shared__ __align__(16) float4 xs[NX];   // gate, up: [token][16 groups][32 slices]; down: [slot][16 groups][8 slices]
    __shared__ __align__(16) float4 hh[128];  // the token's 512 hidden values of the shared expert
    __shared__ float sxs[NT][2][32], bk[NT * 16 > 32 ? NT * 16 : 32], val[2][XW_R], vsh[XW_R];
    __shared__ int id[NT * 8];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, b = blockIdx.x, me = b % NT;
    xw_stamp(0);
    // ---- what everything needs, asked for at once
    constexpr int NL = (NT * 512 + XW_NW * 32 - 1) / (XW_NW * 32);
    float4 v[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k) v[k] = xo_ldif((const float4*)x + tid + k * XW_NW * 32, tid + k * XW_NW * 32 < NT * 512);
    const int e = xo_ldif(ids + tid, tid < NT * 8);
    const float4 hv = xo_ldif((const float4*)(hs + (size_t)me * 512) + tid, tid < 128);
    if (tid < NT * 8) id[tid] = e;
#pragma unroll
    for (int k = 0; k < NL; ++k) {
        const int i = tid + k * XW_NW * 32;
        const float back = xw_scale(v[k]);
        if (i < NT * 512) xs[(i >> 9) * 512 + (i & 15) * 32 + ((i & 511) >> 4)] = v[k];
        if (!lane && i < NT * 512) bk[i >> 5] = back;
    }
    if (tid < 128) hh[(tid & 3) * 32 + (tid >> 2)] = hv;
    __syncthreads();
    xw_stamp(1);
    // ---- gate and up in turns
    xw_gu(tg, [&](auto tt) {
        constexpr int T = decltype(tt)::value;
        const int N = NT * 8 * XW_M, step = XW_NW * XW_B;
        static_assert(XW_NW * XW_B <= 8 * XW_M, "every warp has a row to begin with");
        XwRaw<T> rw;
        int at = wi * XW_B + b;
        const uint32_t bo = (lane >> 2) * sb_bytes<T>();
        auto ask = [&](const uint8_t* W, int i) { rw.load(W + ((size_t)id[i >> 9] * XW_M + (i & 511)) * rbg + bo, lane & 3); };
        ask(Wg, at);
        if (wi < NT) {
            float q[2];
            xw_sums<T>([&](int j) { return xs[wi * 512 + j * 32 + lane]; }, q);
            sxs[wi][0][lane] = q[0], sxs[wi][1][lane] = q[1];
        }
        __syncthreads();
        float gate = 0.f;
#pragma unroll 1
        for (int u = 0; at < N; u ^= 1) {
            const auto cur = rw;
            const int a = at, t = a >> 12, next = at + step;
            if (u) at = next;
            ask(u ? Wg : Wu, at < N ? at : a);  // without a branch, at which the compiler would wait for what is on its way; behind the last one its own row again
            const float sx[2] = {sxs[t][0][lane], sxs[t][1][lane]};
            const float z = xo_sum(kq_slice<T>(cur.get(), lane & 3, [&](int j) { return xs[t * 512 + j * 32 + lane]; }, sx) * bk[t * 16 + (lane >> 1)]);
            if (u && !lane) hid[a] = __fmul_rn(hct::silq_<true>(gate), z);
            gate = z;
        }
    });
    xw_stamp(2);
    // ---- down: the shared expert's rows, then the hidden values
    const int nb = (XW_B - me + NT - 1) / NT, ib = b / NT, r0 = ib * M / nb, nr = (ib + 1) * M / nb - r0, sl = lane >> 3, l8 = lane & 7;
    const float gate = hct::sigq_<true>(__ldcg(sg + me)), wt0 = __ldcg(w + me * 8 + sl), wt1 = __ldcg(w + me * 8 + 4 + sl);
#pragma unroll 1
    for (int r = wi; r < nr; r += XW_NW) {
        Q8Lw q;
        q8l_load(Ws + (size_t)(r0 + r) * rbs, 0, lane, q);
        float a[1] = {0.f};
        sw_dot<1, 1>(q, reinterpret_cast<const float4(&)[1][128]>(hh), lane, 32, a);
        const float s = xo_sum(a[0]);
        if (!lane) vsh[r] = __fmul_rn(s, gate);
    }
    __syncthreads();  // the activations make room
    xw_stamp(3);
    {
        const float* const hp = hid + me * 8 * XW_M;
        const uint4 h0 = xo_vol4(hp + 4 * tid);
        const bool two = tid + XW_NW * 32 < 1024;
        const float* const p1 = hp + 4 * (two ? tid + XW_NW * 32 : tid);
        const uint4 h1 = xo_vol4(p1);
        float4 f0 = xo_get(hp + 4 * tid, h0, tag, err), f1 = xo_get(p1, h1, tag, err);
        auto put = [&](int i, float4 f, bool is) {
            const float back = xw_scale(f);
            if (!is) return;
            xs[((i >> 7) * 16 + (i & 15)) * 8 + ((i & 127) >> 4)] = f;
            if (!lane) bk[i >> 5] = back;
        };
        put(tid, f0, true), put(tid + XW_NW * 32, f1, two);
    }
    xw_dn(td, [&](auto tt) {
        constexpr int T = decltype(tt)::value, NG = kq_ng<T>();
        XwRaw<T> rw;
        // unit i: row i >> 1, its experts 0 to 3 or 4 to 7
        auto ask = [&](int i) { rw.load(Wd + ((size_t)id[me * 8 + 4 * (i & 1) + sl] * M + r0 + (i >> 1)) * rbd + (l8 >> 2) * sb_bytes<T>(), l8 & 3); };
        ask(min(wi, 2 * nr - 1));
        __syncthreads();
        xw_stamp(4);
        static_assert(XW_NW % 2 == 0, "a warp keeps its four experts");
        const int hf = wi & 1, s8 = 4 * hf + sl;
        const float wt = (hf ? wt1 : wt0) * bk[4 * s8 + (l8 >> 1)];
        auto xv = [&](int j) { return xs[(s8 * 16 + j) * 8 + l8]; };
        float sx[NG];
        xw_sums<T>(xv, sx);
#pragma unroll 1
        for (int i = wi; i < 2 * nr; i += XW_NW) {
            const auto cur = rw;
            ask(i + XW_NW < 2 * nr ? i + XW_NW : i);
            const float s = xo_sum(kq_slice<T>(cur.get(), l8 & 3, xv, sx) * wt);
            if (!lane) val[hf][i >> 1] = s;
        }
    });
    __syncthreads();
    xw_stamp(5);
    if (tid < nr) y[(size_t)me * M + r0 + tid] = (val[0][tid] + val[1][tid]) + vsh[tid];
    for (int i = b * XW_NW * 32 + tid; i < nold; i += XW_B * XW_NW * 32) ((uint32_t*)old)[i] = XO_HOLE;
}
}  // namespace
bool experts_whole(const DW& g, const DW& u, const DW& d, const DW& sd, const float* x, const int* ids, const float* w, const float* hs, const float* sg, float* y, int T, int n_used, cudaStream_t st) {
    static const int on = env_int("NEO_EX_WHOLE", 8);  // windows up to this many tokens (0: three launches, as in 1.3); more than 4 in two launches
    Scratch& S = scratch();
    if (T > std::min(on, 2 * XW_T) || n_used != 8 || S.exact || S.many || S.hct_nsm != XW_B || u.type != g.type || (g.type != T_Q4_K && g.type != T_Q5_K) || (d.type != T_Q5_K && d.type != T_Q6_K) || g.K != 2048 || g.M != XW_M ||
        u.M != XW_M || d.K != 512 || d.M != 2048 || sd.type != T_Q8L || sd.K != 512 || sd.M != 2048)
        return false;
    if (T > XW_T) {
        const int a = (T + 1) / 2;
        return experts_whole(g, u, d, sd, x, ids, w, hs, sg, y, a, n_used, st) &&
               experts_whole(g, u, d, sd, x + (size_t)a * 2048, ids + a * 8, w + a * 8, hs + (size_t)a * 512, sg + a, y + (size_t)a * 2048, T - a, n_used, st);
    }
    constexpr size_t half = XW_WORDS / 2;
    if (!S.xo_hid) {
        S.xo_hid = (float*)gpu_alloc(XW_WORDS * 4 + 16, "experts' hidden values");
        CK(cudaMemsetAsync(S.xo_hid, 0xff, XW_WORDS * 4, st));
        CK(cudaMemsetAsync(S.xo_hid + XW_WORDS, 0, 16, st));
    }
    float *const h = S.xo_hid + S.xo_set * half, *const o = S.xo_hid + (1 - S.xo_set) * half;
    const int nold = S.xo_n[1 - S.xo_set] * 8 * XW_M;  // what the launch before wrote is cleared
    S.xo_n[S.xo_set] = T, S.xo_n[1 - S.xo_set] = 0;
    S.xo_set ^= 1;
    static thread_local unsigned count = 0;
    const unsigned tag = ++count;
    unsigned* const err = (unsigned*)(S.xo_hid + XW_WORDS);
#define XW(n) case n: k_ex_whole<n><<<XW_B, XW_NW * 32, 0, st>>>((int)g.type, (int)d.type, g.d, u.d, g.row_bytes, d.d, d.row_bytes, x, ids, w, sd.d, sd.row_bytes, hs, sg, h, o, nold, y, tag, err); break;
    switch (T) { XW(1) XW(2) XW(3) XW(4) }
#undef XW
    CK(cudaGetLastError());
#ifdef NEO_TIMING
    static const bool ts = getenv("NEO_XL_TS") != nullptr;
    static thread_local int calls = 0;
    if (ts && ++calls % 97 == 0) {
        static thread_local unsigned long long hb[XW_B * 8];
        unsigned long long z = ~0ull;
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(hb, xw_ts, sizeof(hb)));
        for (int b = 0; b < XW_B; ++b) z = std::min(z, hb[b * 8]);
        static const char* nm[6] = {"start", "staged", "gate/up", "shared", "hidden", "down"};
        char line[300];
        int at = snprintf(line, sizeof line, "exwhole %d/%d, %d tokens, us:", (int)g.type, (int)d.type, T);
        for (int k = 0; k < 6; ++k) {
            double lo = 1e30, hi = 0;
            for (int b = 0; b < XW_B; ++b) lo = std::min(lo, (hb[b * 8 + k] - z) * 1e-3), hi = std::max(hi, (hb[b * 8 + k] - z) * 1e-3);
            at += snprintf(line + at, sizeof line - at, " %s %.1f-%.1f", nm[k], lo, hi);
        }
        fprintf(stderr, "%s%c", line, 10);
    }
#endif
    return true;
}
}  // namespace neo
