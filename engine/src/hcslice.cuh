// Project Neo: the mixer of short windows, each block with a slice of the columns, so that every value of the residual is read by one block only (hcflow.cuh,
// where 14 blocks read each, moved as many bytes of activations as of weights). 256 units of 32 columns (4 streams x 2,048), 4 or 5 a block:
//   1  the slice of the residual with the last sums added; its squares, a sum a unit, go out; the weights of both matrices are asked for behind these few loads
//   2  every block makes the four norms of a token from the 256 sums; the slice times its norm and weights
//   3  first matrix: the slice's part of all 260 rows goes out; each block adds up a few rows from all 56 parts; the 256 values a token come back
//   4  second matrix: 2 of the 2,048 columns a warp (4 rows each), gates, mean
// Values carry the launch's number: nobody waits for more than what it needs.
#pragma once
#include "hcflow.cuh"

namespace neo {
namespace hct {
__device__ __forceinline__ unsigned long long slice_wait(unsigned long long v, const unsigned long long* p, unsigned tag, unsigned* err) {
    for (unsigned n = 0; (unsigned)(v >> 32) != tag; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = ld_vol(p);
    }
    return v;
}
__device__ __forceinline__ float word_f(unsigned long long v) { return __uint_as_float((unsigned)v); }

constexpr int SLICE_COPIES = 4;
// words: sq [NT][256], part [56][NT][260], lov [SLICE_COPIES][NT][256]
template <int NT>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_slice(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, const float* __restrict__ res, const float* __restrict__ out,
               const float* __restrict__ inject_in, const float* __restrict__ nw, float* __restrict__ res2, unsigned long long* sq, unsigned long long* part,
               unsigned long long* lov, float* __restrict__ mixed, float* __restrict__ inject_out, float eps, unsigned tag, unsigned* err) {
    constexpr int NR = 260, NB = 56, NP = sw_np1<NT>(), HU = 10;  // HU: half units (16 columns) of a block
    __shared__ __align__(16) float4 xs[NT][4][HU];
    __shared__ __align__(16) float4 lo[NT][64];
    __shared__ float sqs[NT * 5], scs[NT * 4], xq[NWARP][8 * NT];
    const int b = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5, l16 = lane & 15, hf = lane >> 4;
    TS(0);
    const int u0 = b * 256 / NB, nu = (b + 1) * 256 / NB - u0, c0 = b * E / NB, nc = (b + 1) * E / NB - c0;
    // ---- few values first
    const int g = min((int)threadIdx.x, 40 * NT - 1), gt = g / 40, gu = min(g % 40 / 8, nu - 1), gu1 = u0 + gu, gs = gu1 >> 6, gi = (gu1 & 63) * 8 + g % 8;
    const bool mine = threadIdx.x < 40 * NT && g % 40 / 8 < nu;
    const float4 vr = __ldcg((const float4*)(res + (size_t)(gt * 4 + gs) * E) + gi), vo = __ldcg((const float4*)(out + (size_t)gt * E) + gi),
                 vn = __ldcg((const float4*)(nw + (size_t)gs * E) + gi);
    constexpr int NQ = (8 * NT + 31) / 32;
    float q0[NQ], q1[NQ], q2[NQ];
    auto qv = [&](int j) { return min(32 * j + lane, 8 * NT - 1); };  // value 8 t + 4 cc + s
    auto qc = [&](int j) { return min(c0 + wid * 2 + (qv(j) >> 2 & 1), E - 1); };
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int v = qv(j), t = v >> 3, s = v & 3, i = qc(j);
        q0[j] = __ldcg(res + (size_t)(t * 4 + s) * E + i), q1[j] = __ldcg(out + (size_t)t * E + i), q2[j] = __ldcg(nw + (size_t)s * E + i);
    }
    // ---- the weights, first matrix: 3 rows a warp x 10 half units, 5 rounds, the next one always on its way. Loops stay loops: 8 KB of code lie close to a
    // block, and what is written out has to be fetched while everything waits
    const int lh = lane % HU, lr = lane / HU, uh = u0 + min(lh >> 1, nu - 1);
    auto down = [&](int k, uint4& q, uint32_t& d) {
        const uint8_t* p = Wdi + (size_t)min((wid + k * NWARP) * 3 + min(lr, 2), NR - 1) * rbdi + (size_t)(uh >> 3) * 272;
        q = q8l_ld128(p + (uh & 7) * 32 + (lh & 1) * 16), d = q8l_ld16(p + 256 + 2 * (uh & 7));
    };
    uint4 qn;
    uint32_t dn;
    down(0, qn, dn);
    // ---- 1
    {
        const float wi = sigm_(inject_in[gt * 4 + gs]) * 2.0f;
        const float4 v = make_float4(vr.x + vo.x * wi, vr.y + vo.y * wi, vr.z + vo.z * wi, vr.w + vo.w * wi);
        if (mine) {
            *((float4*)(res2 + (size_t)(gt * 4 + gs) * E) + gi) = v;
            xs[gt][g & 3][gu * 2 + (g >> 2 & 1)] = make_float4(v.x * vn.x, v.y * vn.y, v.z * vn.z, v.w * vn.w);
        }
        float a = mine ? fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))) : 0.f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (mine && g % 8 == 0) sq[(size_t)gt * 256 + gu1] = flow_word(a, tag);
    }
    TS(1);
    // ---- 2: thread = (token, unit)
    {
        __shared__ float sw[NT * 8];
#pragma unroll 1
        for (int i = threadIdx.x; i < (NT * 256 + NTHR - 1) / NTHR * NTHR; i += NTHR) {
            const unsigned long long* p = sq + min(i, NT * 256 - 1);
            const float a = wsum_(i < NT * 256 ? word_f(slice_wait(ld_vol(p), p, tag, err)) : 0.f);
            if (lane == 0 && i < NT * 256) sw[i >> 5] = a;
        }
        __syncthreads();
        if (threadIdx.x < 4 * NT) scs[threadIdx.x] = rsqrtf((sw[2 * threadIdx.x] + sw[2 * threadIdx.x + 1]) / E + eps);
    }
    __syncthreads();
    if (mine) {
        float4& x = xs[gt][g & 3][gu * 2 + (g >> 2 & 1)];
        const float s = scs[gt * 4 + gs];
        x = make_float4(x.x * s, x.y * s, x.z * s, x.w * s);
    }
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        const int v = 32 * j + lane, t = qv(j) >> 3, s = qv(j) & 3;
        if (v < 8 * NT) xq[wid][v] = (q0[j] + q1[j] * (sigm_(inject_in[t * 4 + s]) * 2.0f)) * q2[j] * scs[t * 4 + s];
    }
    __syncthreads();
    TS(2);
    // the second matrix: (column, streams hf + 2 k), there before the values are back
    uint4 qu[4];
    uint32_t du[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t* p = Wup + (size_t)((hf + 2 * (k & 1)) * E + min(c0 + wid * 2 + (k >> 1), E - 1)) * rbup;
        qu[k] = q8l_ld128(p + 16 * l16), du[k] = q8l_ld16(p + 256 + 2 * (l16 >> 1));
    }
    // ---- 3: a lane's 16 columns are the same in every round: up to 3 tokens' values stay in registers
    constexpr int NX = NT <= 3 ? NT : 0;
    float4 xr[NX ? NX : 1][4];
#pragma unroll
    for (int t = 0; t < NX; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) xr[t][i] = xs[t][i][lh];
#pragma unroll 1
    for (int k = 0; k < 5; ++k) {
        const int row = (wid + k * NWARP) * 3 + lr;
        const uint4 q = qn;
        const float d = lr < 3 && (lh >> 1) < nu ? __half2float(__ushort_as_half((unsigned short)dn)) : 0.f;
        if (k < 4) down(k + 1, qn, dn);
        float f[16];
        sw_q8(q, f);
        auto dot = [&](auto&& x) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = x(i);
                a = fmaf(f[4 * i + 3], v.w, fmaf(f[4 * i + 2], v.z, fmaf(f[4 * i + 1], v.y, fmaf(f[4 * i], v.x, a))));
            }
            return a * d;
        };
        float ac[NX ? NX : 1];
#pragma unroll
        for (int t = 0; t < NX; ++t) ac[t] = dot([&](int i) { return xr[t][i]; });
        auto give = [&](int t, float a) {
            a += __shfl_down_sync(0xffffffffu, a, 5);
            const float a4 = __shfl_down_sync(0xffffffffu, a, 4);
            a += __shfl_down_sync(0xffffffffu, a, 1);
            a += __shfl_down_sync(0xffffffffu, a, 2) + a4;
            if (lh == 0 && lr < 3 && row < NR) part[((size_t)b * NT + t) * NR + row] = flow_word(a, tag);
        };
#pragma unroll
        for (int t = 0; t < NX; ++t) give(t, ac[t]);
        if (!NX)
#pragma unroll 1
            for (int t = 0; t < NT; ++t) give(t, dot([&](int i) { return xs[t][i][lh]; }));
    }
    TS(3);
    {  // a warp a value: the 56 parts of it
        const int n0 = b * NR * NT / NB, nn = (b + 1) * NR * NT / NB - n0;
#pragma unroll 1
        for (int k = wid; k < nn; k += NWARP) {
            const int i = n0 + k, r = i % NR, t = i / NR;
            const unsigned long long *p = part + ((size_t)lane * NT + t) * NR + r, *p2 = part + ((size_t)min(lane + 32, NB - 1) * NT + t) * NR + r;
            const unsigned long long w1 = ld_vol(p), w2 = ld_vol(p2);
            const float v = wsum_(word_f(slice_wait(w1, p, tag, err)) + (lane + 32 < NB ? word_f(slice_wait(w2, p2, tag, err)) : 0.f)) * 0.25f;
            if (r < NLO) {
                const unsigned long long o = flow_word(silu_(v), tag);
                if (lane < SLICE_COPIES) lov[((size_t)lane * NT + t) * NLO + r] = o;
            } else if (lane == 0) inject_out[t * 4 + r - NLO] = v;
        }
    }
    TS(4);
    {
        const unsigned long long* const lp = lov + (size_t)(b % SLICE_COPIES) * NT * NLO;
#pragma unroll 1
        for (int i = threadIdx.x; i < NT * 256; i += NTHR) {
            const int j = i & 255;
            ((float*)lo[i >> 8])[(j / 4 % 4 * 16 + j / 16) * 4 + j % 4] = word_f(slice_wait(ld_vol(lp + i), lp + i, tag, err));
        }
    }
    __syncthreads();
    TS(5);
    // ---- 4
#pragma unroll 1
    for (int cc = 0; cc < 2; ++cc) {
        const uint4 qa = cc ? qu[2] : qu[0], qb = cc ? qu[3] : qu[1];
        const float da = __half2float(__ushort_as_half((unsigned short)(cc ? du[2] : du[0]))), db = __half2float(__ushort_as_half((unsigned short)(cc ? du[3] : du[1])));
        float f[16], h[16];
        sw_q8(qa, f), sw_q8(qb, h);
        // up to 4 tokens at a time; their sums share the exchanges between the lanes
#pragma unroll 1
        for (int t0 = 0; t0 < NT; t0 += 4) {
            constexpr int NG = NT < 4 ? NT : 4, NS = sw_np1<NG>();
            float a[NS], c[NS];
#pragma unroll
            for (int t = 0; t < NS; ++t) {
                a[t] = c[t] = 0.f;
                if (t >= NG || (NT > 4 && t0 + t >= NT)) continue;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = lo[t0 + t][16 * i + l16];
                    a[t] = fmaf(f[4 * i + 3], v.w, fmaf(f[4 * i + 2], v.z, fmaf(f[4 * i + 1], v.y, fmaf(f[4 * i], v.x, a[t]))));
                    c[t] = fmaf(h[4 * i + 3], v.w, fmaf(h[4 * i + 2], v.z, fmaf(h[4 * i + 1], v.y, fmaf(h[4 * i], v.x, c[t]))));
                }
                a[t] *= da, c[t] *= db;
            }
            const float sa = sw_sum<NS, 8>(a, lane), sc = sw_sum<NS, 8>(c, lane);
            const int g = l16 / (16 / NS), t = min(t0 + g, NT - 1), odd = l16 % (16 / NS) & 1;  // lanes 0 and 1 of a token's group: one product each
            const float other = __shfl_up_sync(0xffffffffu, sc, 1);
            float m = sigm_(odd ? other : sa) * xq[wid][8 * t + 4 * cc + hf + 2 * odd];
            m += __shfl_xor_sync(0xffffffffu, m, 1);
            m += __shfl_xor_sync(0xffffffffu, m, 16);
            if (lane < 16 && l16 % (16 / NS) == 0 && t0 + g < NT && wid * 2 + cc < nc) mixed[(size_t)t * E + c0 + wid * 2 + cc] = m * 0.25f;
        }
    }
    TS(6);
}
}  // namespace hct
}  // namespace neo
