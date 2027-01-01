// Project Neo: the mixer of short windows (1 to 4 tokens) without barriers over all blocks, one card. k_hc_tail (hctail.cuh) makes the norm, then the
// first matrix, then the second one, and twice all blocks wait for the last one. Here every block does two things at once, ten warps each:
//   down  one of the 4 streams of 2,048 values: the residual with the last sums added, times the norm's weights, stays in shared memory; the norm itself is
//         one factor a stream, which the sums get at the end. Two rows of the first matrix a warp, 4 x 260 partial sums a token
//   up    four of the 2,048 columns a warp, whose 16 rows of the second matrix are in registers before their input is there
// A value that crosses from the one to the other carries the number of the launch (as the mail between two cards does), so each is used as soon as it is
// written. The residual goes to a second buffer: others still read the first. Products and sums as before in another order: other last digits.
#pragma once
#include "hctail.cuh"

#ifndef FLOW_ORDER
#define FLOW_ORDER 1
#endif
namespace neo {
namespace hct {
#ifdef HCT_TS
__device__ __forceinline__ void tsu_(int k) {
    if (threadIdx.x == NTHR / 2) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        g_ts[blockIdx.x * 8 + k] = t;
    }
}
#define TSU(k) tsu_(k)
#else
#define TSU(k)
#endif
constexpr int FMAX = 4;  // tokens: 4 x 8 KB of the residual, 5 with the rest are over the 48 KB of a block
__device__ __forceinline__ float flow_get(const unsigned long long* p, unsigned tag, unsigned* err) {
    unsigned long long v = ld_vol(p);
    for (unsigned n = 0; (unsigned)(v >> 32) != tag; ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        v = ld_vol(p);
    }
    return __uint_as_float((unsigned)v);
}
__device__ __forceinline__ unsigned long long flow_word(float v, unsigned tag) { return (unsigned long long)tag << 32 | __float_as_uint(v); }

__device__ __forceinline__ ulonglong2 flow_ld2(const unsigned long long* p) {
    ulonglong2 v;
    asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p));
    return v;
}
// the sum of the four streams' words at p, both halves asked for already (a, b)
__device__ __forceinline__ float flow_sum4(ulonglong2 a, ulonglong2 b, const unsigned long long* p, unsigned tag, unsigned* err) {
    for (unsigned n = 0; ((unsigned)(a.x >> 32) ^ tag) | ((unsigned)(a.y >> 32) ^ tag) | ((unsigned)(b.x >> 32) ^ tag) | ((unsigned)(b.y >> 32) ^ tag); ++n) {
        if (n > 1u << 24) {
            *err = tag;
            break;
        }
        a = flow_ld2(p), b = flow_ld2(p + 2);
    }
    return __uint_as_float((unsigned)a.x) + __uint_as_float((unsigned)a.y) + __uint_as_float((unsigned)b.x) + __uint_as_float((unsigned)b.y);
}

template <int NT>
__global__ void __launch_bounds__(NTHR, 1)
    k_hc_flow(const uint8_t* __restrict__ Wdi, size_t rbdi, const uint8_t* __restrict__ Wup, size_t rbup, const float* __restrict__ res, const float* __restrict__ out,
              const float* __restrict__ inject_in, const float* __restrict__ nw, float* __restrict__ res2, unsigned long long* part, unsigned long long* scl,
              float* __restrict__ mixed, float* __restrict__ inject_out, float eps, unsigned tag, unsigned* err) {
    constexpr int NR = 260, NW2 = NWARP / 2, NP = sw_np1<NT>();
    __shared__ __align__(16) float4 xs[NT][512];
    __shared__ __align__(16) float4 lo[NT][64];
    __shared__ float ssp[NT][16], xq[NW2][16 * NT];
    TS(0);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, l16 = lane & 15, hf = lane >> 4;
    const bool dn = wid < NW2;
    const int s = blockIdx.x % 4, ib = blockIdx.x / 4, w2 = dn ? wid : wid - NW2;
    const int row = (ib * NW2 + w2) * 2;                    // down: rows row, row + 1
    const int col = (blockIdx.x * NW2 + w2) * 4;            // up: columns col .. col + 3
    // up: the residual's values it will weigh, 16 a token: (column, stream)
    if (!dn) {
#pragma unroll
        for (int j = 0; j < (16 * NT + 31) / 32; ++j) {
            const int v = 32 * j + lane, t = min(v / 16, NT - 1), sq = v % 4, i = min(col + v % 16 / 4, E - 1);
            const float r = (res[(size_t)(t * 4 + sq) * E + i] + out[(size_t)t * E + i] * (sigm_(inject_in[t * 4 + sq]) * 2.0f)) * nw[(size_t)sq * E + i];
            if (v < 16 * NT) xq[w2][v] = r;
        }
    }
#if FLOW_ORDER == 0
    // the weights: down 2 rows x 4 chunks, up 8 halves (column c, streams hf + 2 k); 8 words either way
    uint4 q[8];
    uint32_t d[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t* p;
        if (dn) p = Wdi + (size_t)min(row + (k >> 2), NR - 1) * rbdi + (size_t)(s * 8 + 2 * (k & 3) + hf) * 272;
        else p = Wup + (size_t)((hf + 2 * (k & 1)) * E + min(col + (k >> 1), E - 1)) * rbup;
        q[k] = q8l_ld128(p + 16 * l16), d[k] = q8l_ld16(p + 256 + 2 * (l16 >> 1));
    }
#endif
    // the stream's values, 128 a warp at a time, all asked for at once
    constexpr int NC = (16 * NT + NWARP - 1) / NWARP;
    float4 vr[NC], vo[NC], vn[NC];
    auto grp = [&](int k) { return (min(wid + k * NWARP, 16 * NT - 1) & 15) * 32 + lane; };
    auto tok = [&](int k) { return min(wid + k * NWARP, 16 * NT - 1) >> 4; };
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        vr[k] = __ldcg((const float4*)(res + (size_t)(tok(k) * 4 + s) * E) + grp(k));
        vo[k] = __ldcg((const float4*)(out + (size_t)tok(k) * E) + grp(k));
        vn[k] = __ldcg((const float4*)(nw + (size_t)s * E) + grp(k));
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int c = wid + k * NWARP, t = tok(k), g = grp(k);
        const float wi = sigm_(inject_in[t * 4 + s]) * 2.0f;
        const float4 v = make_float4(vr[k].x + vo[k].x * wi, vr[k].y + vo[k].y * wi, vr[k].z + vo[k].z * wi, vr[k].w + vo[k].w * wi);
        const float ss = wsum_(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        if (c < 16 * NT) {
            if (ib == 0) *((float4*)(res2 + (size_t)(t * 4 + s) * E) + g) = v;
            xs[t][(g & ~127) + 32 * (g & 3) + (g & 127) / 4] = make_float4(v.x * vn[k].x, v.y * vn[k].y, v.z * vn[k].z, v.w * vn[k].w);
            if (lane == 0) ssp[t][c & 15] = ss;
        }
    }
#if FLOW_ORDER == 1  // the few values that everything waits for first: behind the weights each would take several times as long
    // the weights: down 2 rows x 4 chunks, up 8 halves (column c, streams hf + 2 k); 8 words either way
    uint4 q[8];
    uint32_t d[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t* p;
        if (dn) p = Wdi + (size_t)min(row + (k >> 2), NR - 1) * rbdi + (size_t)(s * 8 + 2 * (k & 3) + hf) * 272;
        else p = Wup + (size_t)((hf + 2 * (k & 1)) * E + min(col + (k >> 1), E - 1)) * rbup;
        q[k] = q8l_ld128(p + 16 * l16), d[k] = q8l_ld16(p + 256 + 2 * (l16 >> 1));
    }
#endif
    TS(1);
    __syncthreads();
    TS(2);
    if (dn) {
        // the norm's factor of every token; lanes 32 / NP * t .. have token t's sums below
        const int tl = lane / (32 / NP);
        float sc = 0.f;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = ssp[t][l16];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            v = rsqrtf(v / E + eps);
            if (t == tl) sc = v;
            if (ib == 0 && w2 == 0 && lane == 0) scl[t * 4 + s] = flow_word(v, tag);
        }
        if (row < NR) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float acc[NP];
#pragma unroll
                for (int c = 0; c < NP; ++c) acc[c] = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    Q8Lw w;
                    w.q = q[4 * r + k], w.d = d[4 * r + k];
                    sw_dot<NT, NP>(w, xs, 128 * k + lane, 32, acc);
                }
                const float v = sw_sum<NP>(acc, lane);
                if (lane % (32 / NP) == 0 && tl < NT) part[(size_t)(tl * NR + row + r) * 4 + s] = flow_word(v * sc, tag);
            }
        }
        TS(3);
        __syncthreads();
        return;
    }
    // up: the 256 values a token, sums of the 4 streams
    constexpr int NI = (NT * 256 + NW2 * 32 - 1) / (NW2 * 32);
    ulonglong2 ga[NI], gb[NI];
    const int i0 = threadIdx.x - NW2 * 32;
    auto at = [&](int k) { const int i = min(i0 + k * NW2 * 32, NT * 256 - 1); return part + (size_t)((i >> 8) * NR + (i & 255)) * 4; };
#pragma unroll
    for (int k = 0; k < NI; ++k) ga[k] = flow_ld2(at(k)), gb[k] = flow_ld2(at(k) + 2);
#pragma unroll
    for (int k = 0; k < NI; ++k) {
        const int i = i0 + k * NW2 * 32, j = i & 255;
        if (i < NT * 256) ((float*)lo[i >> 8])[(j / 4 % 4 * 16 + j / 16) * 4 + j % 4] = silu_(flow_sum4(ga[k], gb[k], at(k), tag, err) * 0.25f);
    }
    if (blockIdx.x == 0 && w2 == 0 && lane < 4 * NT) {
        const unsigned long long* p = part + (size_t)(lane / 4 * NR + 256 + lane % 4) * 4;
        inject_out[lane] = flow_sum4(flow_ld2(p), flow_ld2(p + 2), p, tag, err) * 0.25f;
    }
    float sc[(4 * NT + 31) / 32];
    sc[0] = lane < 4 * NT ? flow_get(scl + lane, tag, err) : 0.f;
    TSU(4);
    __syncthreads();
    TSU(5);
    if (col >= E) return;
    const int tl = l16 / (16 / (NP < 2 ? 1 : NP));
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {  // two columns at a time, 4 rows a half warp
        float acc[4][NP];
        uint4 qh[4];
        float dh[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            qh[r] = h ? q[4 + r] : q[r], dh[r] = __half2float(__ushort_as_half((unsigned short)(h ? d[4 + r] : d[r])));
#pragma unroll
            for (int c = 0; c < NP; ++c) acc[r][c] = 0.f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t u = (i == 0 ? qh[r].x : i == 1 ? qh[r].y : i == 2 ? qh[r].z : qh[r].w) ^ 0x80808080u;
#pragma unroll
                for (int k = 0; k < 4; ++k) f[r][k] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7440 + k)) - 8388736.0f;
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 v = lo[t][16 * i + l16];
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[r][t] = fmaf(f[r][3], v.w, fmaf(f[r][2], v.z, fmaf(f[r][1], v.y, fmaf(f[r][0], v.x, acc[r][t]))));
            }
        }
        float g[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < NT; ++c) acc[r][c] *= dh[r];
            g[r] = sw_sum<NP, 8>(acc[r], lane);
        }
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {  // rows 2 cc + k: column 2 h + cc, streams hf + 2 k
            const float a = sigm_(g[2 * cc]), b = sigm_(g[2 * cc + 1]);
            const int t = min(tl, NT - 1), v = 16 * t + (2 * h + cc) * 4 + hf;
            float m = a * (xq[w2][v] * __shfl_sync(0xffffffffu, sc[0], 4 * t + hf)) + b * (xq[w2][v + 2] * __shfl_sync(0xffffffffu, sc[0], 4 * t + hf + 2));
            m += __shfl_xor_sync(0xffffffffu, m, 16);
            if (lane < 16 && l16 % (16 / NP) == 0 && tl < NT) mixed[(size_t)tl * E + col + 2 * h + cc] = m * 0.25f;
        }
    }
    TSU(6);
}
}  // namespace hct
}  // namespace neo
