// Project Neo: per-lane dot products of 8 weights with NC activation columns, without dequantizing each weight first.
// The quantized integers become floats with one byte-permute and one add (0x4B0000qq is 2^23 + qq as a float),
// the block scales are applied once per 8 values: sum_i (d q_i - m) x_i = d sum_i q_i x_i - m sum_i x_i. Same values
// as dq8 times x up to fp32 rounding order (the engine's exactness rule allows reordering at equal precision).
// Lane j covers values 8j..8j+7 of the 256-value super-block s, as in dequant.cuh.
#pragma once
#include "dequant.cuh"

namespace solo {

// Lookup tables of the IQ formats. Lanes index them at random, which the read-only cache serves one line at a
// time; kernels copy them into shared memory (qtab_load) and pass those pointers.
struct QTab {
    const uint32_t* g = nullptr;   // grid (iq2: 8-byte entries, iq3/iq1: 4-byte)
    const uint8_t* ks = nullptr;   // ksigns_iq2xs
    const int8_t* kv = nullptr;    // kvalues_iq4nl
};

template <int T> __host__ __device__ constexpr int qtab_grid_words() {
    return (T == T_IQ2_XXS || T == T_2XXL) ? 512 : (T == T_IQ2_XS || T == T_2XSL) ? 1024
         : (T == T_IQ2_S || T == T_2SL) ? 2048 : (T == T_IQ3_XXS || T == T_3XXL) ? 256
         : (T == T_IQ3_S || T == T_I3L || T == T_I3L8) ? 512 : T == T_IQ1_M ? 2048 : 0;
}
template <int T> __host__ __device__ constexpr bool qtab_ks() {  // signs through ksigns_iq2xs
    return T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ3_XXS || T == T_2XXL || T == T_2XSL || T == T_3XXL;
}
// shared words a kernel reserves for type T's tables
template <int T> __host__ __device__ constexpr int qtab_words() {
    return qtab_grid_words<T>() + (qtab_ks<T>() ? 32 : 0) +
           (T == T_IQ4_XS ? 4 : 0);
}

template <int T> __device__ __forceinline__ const uint32_t* qtab_grid_src() {
    if constexpr (T == T_IQ2_XXS || T == T_2XXL) return (const uint32_t*)iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS || T == T_2XSL) return (const uint32_t*)iq2xs_grid;
    else if constexpr (T == T_IQ2_S || T == T_2SL) return (const uint32_t*)iq2s_grid;
    else if constexpr (T == T_IQ3_XXS || T == T_3XXL) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S || T == T_I3L || T == T_I3L8) return iq3s_grid;
    else if constexpr (T == T_IQ1_M) return iq1s_grid_gpu;
    else return nullptr;
}

// copy T's tables into sm (qtab_words<T>() words) with the block's threads; the caller synchronizes
template <int T> __device__ __forceinline__ QTab qtab_load(uint32_t* sm) {
    QTab tb;
    constexpr int GW = qtab_grid_words<T>();
    if constexpr (GW > 0) {
        const uint32_t* src = qtab_grid_src<T>();
        for (int i = threadIdx.x; i < GW; i += blockDim.x) sm[i] = __ldg(src + i);
        tb.g = sm;
    }
    if constexpr (qtab_ks<T>()) {
        for (int i = threadIdx.x; i < 128; i += blockDim.x) ((uint8_t*)(sm + GW))[i] = ksigns_iq2xs[i];
        tb.ks = (const uint8_t*)(sm + GW);
    }
    if constexpr (T == T_IQ4_XS) {
        for (int i = threadIdx.x; i < 16; i += blockDim.x) ((int8_t*)sm)[i] = kvalues_iq4nl[i];
        tb.kv = (const int8_t*)sm;
    }
    return tb;
}

// float of byte i (0..3) of w, plus 2^23
__device__ __forceinline__ float bf_(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440 + i)); }
constexpr float MAGIC = 8388608.0f;

// weight loads through L2 only (ld.global.cg): on the P100 the texture path (__ldg / ld.global.nc) delivers far less
// bandwidth for streaming weights (bench_q8r: 254 vs 443 GB/s at 2048 x 8192)
__device__ __forceinline__ uint4 ldw128(const uint4* p) {
#ifdef SOLO_LDG_WEIGHTS
    return __ldg(p);
#else
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ uint32_t ldw32(const uint32_t* p) {
#ifdef SOLO_LDG_WEIGHTS
    return __ldg(p);
#else
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {  // unaligned-safe 4-byte read (2-byte aligned at least)
    const uint16_t* h = (const uint16_t*)p;
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

// generic: dequantize, then multiply
template <int T, int NC>
__device__ __forceinline__ void dot8(const uint8_t* __restrict__ b, int s, int lane, const float (&xv)[NC][8],
                                     float (&acc)[NC]) {
    float v[8];
    dq8<T>(b, s, lane, v);
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[c] = fmaf(v[k], xv[c][k], acc[c]);
}

// sum_k q_k x_k for 8 unsigned bytes in (w0, w1), q_k + off as floats (off folds a bias into the magic constant)
template <int NC>
__device__ __forceinline__ void qdot8(uint32_t w0, uint32_t w1, float off, const float (&xv)[NC][8], float (&s)[NC]) {
    float q[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = bf_(w0, i) - off;
        q[i + 4] = bf_(w1, i) - off;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a = fmaf(q[k], xv[c][k], a);
        s[c] = a;
    }
}

template <int NC>
__device__ __forceinline__ void xsum8(const float (&xv)[NC][8], float (&s)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += xv[c][k];
        s[c] = a;
    }
}


#define SOLO_DOT_Q8_0                                                                                       \
    const block_q8_0* bl = (const block_q8_0*)b + s * 8 + lane / 4;                                         \
    const float d = __half2float(bl->d);                                                                    \
    const uint8_t* q = (const uint8_t*)bl->qs + (lane % 4) * 8;                                             \
    const uint32_t w0 = ld32u(q) ^ 0x80808080u, w1 = ld32u(q + 4) ^ 0x80808080u;                            \
    float sq[NC];                                                                                           \
    qdot8<NC>(w0, w1, MAGIC + 128.0f, xv, sq);                                                              \
    _Pragma("unroll") for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, sq[c], acc[c]);


}  // namespace solo

// The specializations are written as one function template per type, dispatched by dotq<T, NC>.
namespace solo {

template <int T, int NC>
__device__ __forceinline__ void dotq(const uint8_t* __restrict__ b, int s, int lane, const float (&xv)[NC][8],
                                     float (&acc)[NC], const QTab& tb) {
    if constexpr (T == T_Q8_0) {
        SOLO_DOT_Q8_0
    } else if constexpr (T == T_Q8L) {
        const uint8_t* bl = b + (size_t)s * 272;
        const float d = __half2float(((const __half*)(bl + 256))[lane / 4]);
        const uint2 w = *(const uint2*)(bl + 8 * lane);
        float sq[NC];
        qdot8<NC>(w.x ^ 0x80808080u, w.y ^ 0x80808080u, MAGIC + 128.0f, xv, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, sq[c], acc[c]);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int g = lane / 8, w = (lane % 8) * 8, hi = w >= 32, l = w & 31;
        const uint8_t* xb = b + (size_t)s * QT<T>::BYTES;
        const half2 dm = *(const half2*)xb;
        const uint8_t* scales = xb + 4;
        uint8_t sc, m;
        k4_scale_min(2 * g + hi, scales, sc, m);
        const float d1 = __low2float(dm) * sc, m1 = __high2float(dm) * m;
        const uint8_t* qs = xb + 4 + 12 + (T == T_Q5_K ? 32 : 0) + 32 * g + l;
        uint32_t w0 = ld32u(qs), w1 = ld32u(qs + 4);
        if (hi) {
            w0 >>= 4;
            w1 >>= 4;
        }
        w0 &= 0x0F0F0F0Fu;
        w1 &= 0x0F0F0F0Fu;
        if constexpr (T == T_Q5_K) {
            const uint8_t* qh = xb + 16 + l;
            const int bit = 2 * g + hi;
            w0 |= ((ld32u(qh) >> bit) & 0x01010101u) << 4;
            w1 |= ((ld32u(qh + 4) >> bit) & 0x01010101u) << 4;
        }
        float sq[NC], sx[NC];
        qdot8<NC>(w0, w1, MAGIC, xv, sq);
        xsum8<NC>(xv, sx);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += d1 * sq[c] - m1 * sx[c];
    } else if constexpr (T == T_Q6_K) {
        const uint8_t* xb = b + (size_t)s * QT<T>::BYTES;
        const int ip = lane / 16, qq = (lane % 16) / 4, l = (lane % 4) * 8;
        const uint8_t* ql = xb + 64 * ip + (qq & 1) * 32 + l;
        const uint8_t* qh = xb + 128 + 32 * ip + l;
        const int8_t sc = (int8_t)xb[192 + 8 * ip + 2 * qq + l / 16];
        const float d = __half2float(*(const half*)(xb + 208)) * sc;
        uint32_t w0 = ld32u(ql), w1 = ld32u(ql + 4);
        if (qq >= 2) {
            w0 >>= 4;
            w1 >>= 4;
        }
        const int sh = 2 * qq;
        w0 = (w0 & 0x0F0F0F0Fu) | (((ld32u(qh) >> sh) & 0x03030303u) << 4);
        w1 = (w1 & 0x0F0F0F0Fu) | (((ld32u(qh + 4) >> sh) & 0x03030303u) << 4);
        float sq[NC];
        qdot8<NC>(w0, w1, MAGIC + 32.0f, xv, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d, sq[c], acc[c]);
    } else if constexpr (T == T_IQ4_XS) {
        const block_iq4_xs* x = (const block_iq4_xs*)b + s;
        const int ib = lane / 4, w = (lane % 4) * 8, hi = w >= 16;
        const uint8_t* q4 = x->qs + 16 * ib + (w & 15);
        const float d = (float)x->d *
                        ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
        uint32_t w0 = ld32u(q4), w1 = ld32u(q4 + 4);
        if (hi) {
            w0 >>= 4;
            w1 >>= 4;
        }
        w0 &= 0x0F0F0F0Fu;
        w1 &= 0x0F0F0F0Fu;
        float q[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = (float)tb.kv[(w0 >> (8 * i)) & 15];
            q[i + 4] = (float)tb.kv[(w1 >> (8 * i)) & 15];
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) a = fmaf(q[k], xv[c][k], a);
            acc[c] = fmaf(d, a, acc[c]);
        }
    } else if constexpr (T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS || T == T_IQ3_S) {
        // grid magnitudes (bytes) with sign bits: x is negated by flipping its sign bit
        const int il = lane % 4, ib = lane / 4;
        float d;
        uint32_t g0, g1, signs;
        if constexpr (T == T_IQ2_XXS) {
            const block_iq2_xxs* x = (const block_iq2_xxs*)b + s;
            const uint16_t* q2 = x->qs + 4 * ib;
            const uint8_t* aux8 = (const uint8_t*)q2;
            const uint2 gv = ((const uint2*)tb.g)[aux8[il]];
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
            signs = tb.ks[(aux32 >> 7 * il) & 127];
            g0 = gv.x;
            g1 = gv.y;
        } else if constexpr (T == T_IQ2_XS) {
            const block_iq2_xs* x = (const block_iq2_xs*)b + s;
            const uint16_t qv = x->qs[4 * ib + il];
            const uint2 gv = ((const uint2*)tb.g)[qv & 511];
            d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
            signs = tb.ks[qv >> 9];
            g0 = gv.x;
            g1 = gv.y;
        } else if constexpr (T == T_IQ2_S) {
            const block_iq2_s* x = (const block_iq2_s*)b + s;
            const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
            d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
            signs = x->qs[QK_K / 8 + 4 * ib + il];
            g0 = gv.x;
            g1 = gv.y;
        } else if constexpr (T == T_IQ3_XXS) {
            const block_iq3_xxs* x = (const block_iq3_xxs*)b + s;
            const uint8_t* q3 = x->qs + 8 * ib;
            const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
            g0 = tb.g[q3[2 * il + 0]];
            g1 = tb.g[q3[2 * il + 1]];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
            signs = tb.ks[(aux32 >> 7 * il) & 127];
        } else {
            const block_iq3_s* x = (const block_iq3_s*)b + s;
            const uint8_t* qs = x->qs + 8 * ib;
            g0 = tb.g[qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)];
            g1 = tb.g[qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)];
            d = (float)x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
            signs = x->signs[4 * ib + il];
        }
        float q[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = __uint_as_float(__float_as_uint(bf_(g0, i) - MAGIC) ^ (((signs >> i) & 1u) << 31));
            q[i + 4] = __uint_as_float(__float_as_uint(bf_(g1, i) - MAGIC) ^ (((signs >> (i + 4)) & 1u) << 31));
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) a = fmaf(q[k], xv[c][k], a);
            acc[c] = fmaf(d, a, acc[c]);
        }
    } else if constexpr (T == T_IQ1_M) {
        const block_iq1_m* x = (const block_iq1_m*)b + s;
        const int il = lane % 4, ib = lane / 4;
        const uint16_t* sc = (const uint16_t*)x->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const int ib16 = 2 * ib + il / 2;
        const float d = (float)scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
        const float delta = x->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
        const uint32_t g = tb.g[x->qs[4 * ib + il] | (((x->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
        const uint32_t w0 = g & 0x0f0f0f0fu, w1 = (g >> 4) & 0x0f0f0f0fu;
        float sq[NC], sx[NC];
        qdot8<NC>(w0, w1, MAGIC, xv, sq);
        xsum8<NC>(xv, sx);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += d * (sq[c] + delta * sx[c]);
    } else {
        dot8<T, NC>(b, s, lane, xv, acc);
    }
}

}  // namespace solo

namespace solo {

// dq8 with the lookup tables from shared memory (same arithmetic as dequant.cuh, so the same values)
template <int T>
__device__ __forceinline__ void dq8t(const uint8_t* __restrict__ row, int sb, int j, float* v, const QTab& tb) {
    const int il = j % 4, ib = j / 4;
    if constexpr (T == T_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)row + sb;
        const uint16_t* q2 = x->qs + 4 * ib;
        const uint2 gv = ((const uint2*)tb.g)[((const uint8_t*)q2)[il]];
        const uint8_t* grid = (const uint8_t*)&gv;
        const uint32_t aux32 = q2[2] | (q2[3] << 16);
        const float d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.25f;
        const uint8_t signs = tb.ks[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
    } else if constexpr (T == T_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)row + sb;
        const uint16_t qv = x->qs[4 * ib + il];
        const uint2 gv = ((const uint2*)tb.g)[qv & 511];
        const uint8_t* grid = (const uint8_t*)&gv;
        const float d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = tb.ks[qv >> 9];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
    } else if constexpr (T == T_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)row + sb;
        const uint2 gv = ((const uint2*)tb.g)[x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)];
        const uint8_t* grid = (const uint8_t*)&gv;
        const float d = (float)x->d * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * grid[i] * ((signs >> i) & 1 ? -1.f : 1.f);
    } else if constexpr (T == T_IQ3_XXS) {
        const block_iq3_xxs* x = (const block_iq3_xxs*)row + sb;
        const uint8_t* q3 = x->qs + 8 * ib;
        const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
        const uint32_t g1v = tb.g[q3[2 * il + 0]], g2v = tb.g[q3[2 * il + 1]];
        const uint8_t* grid1 = (const uint8_t*)&g1v;
        const uint8_t* grid2 = (const uint8_t*)&g2v;
        const uint32_t aux32 = gas[0] | (gas[1] << 16);
        const float d = (float)x->d * (0.5f + (aux32 >> 28)) * 0.5f;
        const uint8_t signs = tb.ks[(aux32 >> 7 * il) & 127];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i + 0] = d * grid1[i] * ((signs >> i) & 1 ? -1.f : 1.f);
            v[i + 4] = d * grid2[i] * ((signs >> (i + 4)) & 1 ? -1.f : 1.f);
        }
    } else if constexpr (T == T_IQ3_S) {
        const block_iq3_s* x = (const block_iq3_s*)row + sb;
        const uint8_t* qs = x->qs + 8 * ib;
        const uint32_t g1v = tb.g[qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)];
        const uint32_t g2v = tb.g[qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)];
        const uint8_t* grid1 = (const uint8_t*)&g1v;
        const uint8_t* grid2 = (const uint8_t*)&g2v;
        const float d = (float)x->d * (1 + 2 * ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
        const uint8_t signs = x->signs[4 * ib + il];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i + 0] = d * grid1[i] * ((signs >> i) & 1 ? -1.f : 1.f);
            v[i + 4] = d * grid2[i] * ((signs >> (i + 4)) & 1 ? -1.f : 1.f);
        }
    } else if constexpr (T == T_IQ1_M) {
        const block_iq1_m* x = (const block_iq1_m*)row + sb;
        const uint16_t* sc = (const uint16_t*)x->scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const int ib16 = 2 * ib + il / 2;
        const float d = (float)scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
        const float delta = x->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
        uint32_t grid32[2];
        const int8_t* q = (const int8_t*)grid32;
        grid32[0] = tb.g[x->qs[4 * ib + il] | (((x->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
        grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
        grid32[0] &= 0x0f0f0f0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * (q[i] + delta);
    } else if constexpr (T == T_IQ4_XS) {
        const block_iq4_xs* x = (const block_iq4_xs*)row + sb;
        const int w = il * 8, hi = w >= 16;
        const uint8_t* q4 = x->qs + 16 * ib + (w & 15);
        const float d = (float)x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = d * tb.kv[hi ? (q4[i] >> 4) : (q4[i] & 0xf)];
    } else {
        dq8<T>(row, sb, j, v);
    }
}

}  // namespace solo

// ---------------------------------------------------------------- half2 test path (SOLO_HALF2, off by default)
// Activations arrive as fp16, scaled per (column, super-block) by a power of two 2^e so the largest |x| is in
// [32, 64); xi = 2^-e undoes it in fp32. Each lane's 8-term sub-block dot is done with half2: two fp16 partial sums of
// 4 products each (even and odd positions), converted to fp32 and added. Block scales, mins and the row sum stay
// fp32. Bounds: |q| <= 128 and |x| < 64 give partial sums < 4 * 8192 = 32768 < 65504.
namespace solo {

template <int T> __host__ __device__ constexpr bool h2_type() {
    return T == T_Q8_0 || T == T_Q8L || T == T_Q4_K || T == T_Q5_K || T == T_Q6_K || T == T_IQ4_XS;
}

__device__ __forceinline__ half2 u2h2(uint32_t u) { return *reinterpret_cast<half2*>(&u); }

// 8 unsigned bytes in (w0, w1) as 1024 + q (fp16 magic 0x64qq), minus (1024 + off), exact
__device__ __forceinline__ void hq8(uint32_t w0, uint32_t w1, half2 off2, half2 (&q)[4]) {
    q[0] = __hsub2(u2h2(__byte_perm(w0, 0x64646464u, 0x5140)), off2);
    q[1] = __hsub2(u2h2(__byte_perm(w0, 0x64646464u, 0x5342)), off2);
    q[2] = __hsub2(u2h2(__byte_perm(w1, 0x64646464u, 0x5140)), off2);
    q[3] = __hsub2(u2h2(__byte_perm(w1, 0x64646464u, 0x5342)), off2);
}

template <int NC>
__device__ __forceinline__ void hdot8(const half2 (&q)[4], const half2 (&xh)[NC][4], float (&s)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        half2 a = __hmul2(q[0], xh[c][0]);
        a = __hfma2(q[1], xh[c][1], a);
        a = __hfma2(q[2], xh[c][2], a);
        a = __hfma2(q[3], xh[c][3], a);
        s[c] = __low2float(a) + __high2float(a);
    }
}

template <int T, int NC>
__device__ __forceinline__ void dotq_h(const uint8_t* __restrict__ b, int s, int lane, const half2 (&xh)[NC][4],
                                       const float (&xi)[NC], const float (&xs)[NC], float (&acc)[NC],
                                       const QTab& tb) {
    half2 q[4];
    float sq[NC];
    if constexpr (T == T_Q8_0) {
        const block_q8_0* bl = (const block_q8_0*)b + s * 8 + lane / 4;
        const float d = __half2float(bl->d);
        const uint8_t* qp = (const uint8_t*)bl->qs + (lane % 4) * 8;
        hq8(ld32u(qp) ^ 0x80808080u, ld32u(qp + 4) ^ 0x80808080u, __float2half2_rn(1152.0f), q);
        hdot8<NC>(q, xh, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d * xi[c], sq[c], acc[c]);
    } else if constexpr (T == T_Q8L) {
        const uint8_t* bl = b + (size_t)s * 272;
        const float d = __half2float(((const __half*)(bl + 256))[lane / 4]);
        const uint2 w = *(const uint2*)(bl + 8 * lane);
        hq8(w.x ^ 0x80808080u, w.y ^ 0x80808080u, __float2half2_rn(1152.0f), q);
        hdot8<NC>(q, xh, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d * xi[c], sq[c], acc[c]);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int g = lane / 8, w = (lane % 8) * 8, hi = w >= 32, l = w & 31;
        const uint8_t* xb = b + (size_t)s * QT<T>::BYTES;
        const half2 dm = *(const half2*)xb;
        uint8_t sc, m;
        k4_scale_min(2 * g + hi, xb + 4, sc, m);
        const float d1 = __low2float(dm) * sc, m1 = __high2float(dm) * m;
        const uint8_t* qs = xb + 4 + 12 + (T == T_Q5_K ? 32 : 0) + 32 * g + l;
        uint32_t w0 = ld32u(qs), w1 = ld32u(qs + 4);
        if (hi) {
            w0 >>= 4;
            w1 >>= 4;
        }
        w0 &= 0x0F0F0F0Fu;
        w1 &= 0x0F0F0F0Fu;
        if constexpr (T == T_Q5_K) {
            const uint8_t* qh = xb + 16 + l;
            const int bit = 2 * g + hi;
            w0 |= ((ld32u(qh) >> bit) & 0x01010101u) << 4;
            w1 |= ((ld32u(qh + 4) >> bit) & 0x01010101u) << 4;
        }
        // centered (q - 8 or q - 16, exact) so the fp16 partial sums carry no large bias that the min term would cancel
        constexpr float QC = T == T_Q5_K ? 16.0f : 8.0f;
        hq8(w0, w1, __float2half2_rn(1024.0f + QC), q);
        hdot8<NC>(q, xh, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += (d1 * xi[c]) * sq[c] + (QC * d1 - m1) * xs[c];
    } else if constexpr (T == T_Q6_K) {
        const uint8_t* xb = b + (size_t)s * QT<T>::BYTES;
        const int ip = lane / 16, qq = (lane % 16) / 4, l = (lane % 4) * 8;
        const uint8_t* ql = xb + 64 * ip + (qq & 1) * 32 + l;
        const uint8_t* qh = xb + 128 + 32 * ip + l;
        const int8_t sc = (int8_t)xb[192 + 8 * ip + 2 * qq + l / 16];
        const float d = __half2float(*(const half*)(xb + 208)) * sc;
        uint32_t w0 = ld32u(ql), w1 = ld32u(ql + 4);
        if (qq >= 2) {
            w0 >>= 4;
            w1 >>= 4;
        }
        const int sh = 2 * qq;
        w0 = (w0 & 0x0F0F0F0Fu) | (((ld32u(qh) >> sh) & 0x03030303u) << 4);
        w1 = (w1 & 0x0F0F0F0Fu) | (((ld32u(qh + 4) >> sh) & 0x03030303u) << 4);
        hq8(w0, w1, __float2half2_rn(1056.0f), q);
        hdot8<NC>(q, xh, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d * xi[c], sq[c], acc[c]);
    } else if constexpr (T == T_IQ4_XS) {
        const block_iq4_xs* x = (const block_iq4_xs*)b + s;
        const int ib = lane / 4, w = (lane % 4) * 8, hi = w >= 16;
        const uint8_t* q4 = x->qs + 16 * ib + (w & 15);
        const float d = (float)x->d *
                        ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
        uint32_t w0 = ld32u(q4), w1 = ld32u(q4 + 4);
        if (hi) {
            w0 >>= 4;
            w1 >>= 4;
        }
        // table values + 128 as bytes, then the same magic
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            b0 |= (uint32_t)(uint8_t)(tb.kv[(w0 >> (8 * i)) & 15] + 128) << (8 * i);
            b1 |= (uint32_t)(uint8_t)(tb.kv[(w1 >> (8 * i)) & 15] + 128) << (8 * i);
        }
        hq8(b0, b1, __float2half2_rn(1152.0f), q);
        hdot8<NC>(q, xh, sq);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(d * xi[c], sq[c], acc[c]);
    }
}

}  // namespace solo
