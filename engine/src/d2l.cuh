// Project Neo: D2L, lane-sliced re-arrangements of the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS expert matrices, made at load
// (same bytes, same values; SOLO_D2L). Included by dequant.cuh after i3l.cuh.
//
// A row is cut into slices of 64 values, 8 slices form a chunk (two super-blocks), and word j of slice l sits at
// chunk + (8 j + l) 4, so 8 lanes read whole 32-byte sectors and every field a lane needs is in its own aligned words:
//   T_2XXL (16.5 B/slice): words 0, 2: the 4 grid indices (bytes) of 32 values; words 1, 3: their 4 7-bit sign indices
//          and the 4-bit scale (the original 32-bit word);
//   T_2XSL (18.5 B): words 0-3: the 8 original u16 (9-bit grid index, 7-bit sign index); then one u16 per slice: the four
//          4-bit scales of its 16-value groups;
//   T_2SL  (20.5 B): words 0-1: the 8 sign bytes; words 2-4: the 8 10-bit grid indices as one bit stream (80 bits), and
//          in the upper half of word 4 the four 4-bit scales;
//   T_3XXL (24.5 B): words 0-3: the 16 grid indices (bytes); words 4-5: sign indices and scale of each 32 values.
// The chunk ends with one u16 per 4 slices: the super-block's fp16 d.
#pragma once

namespace solo {

template <> struct QT<T_2XXL> { static constexpr int BLK = 256, BYTES = 66; };
template <> struct QT<T_2XSL> { static constexpr int BLK = 256, BYTES = 74; };
template <> struct QT<T_2SL> { static constexpr int BLK = 256, BYTES = 82; };
template <> struct QT<T_3XXL> { static constexpr int BLK = 256, BYTES = 98; };

template <int T> __host__ __device__ constexpr bool d2_type() {
    return T == T_2XXL || T == T_2XSL || T == T_2SL || T == T_3XXL;
}
template <int T> __host__ __device__ constexpr int d2_src() {
    return T == T_2XXL ? T_IQ2_XXS : T == T_2XSL ? T_IQ2_XS : T == T_2SL ? T_IQ2_S : T == T_3XXL ? T_IQ3_XXS : T;
}
template <int T> __host__ __device__ constexpr int d2_words() { return T == T_2SL ? 5 : T == T_3XXL ? 6 : 4; }
template <int T> __host__ __device__ constexpr int d2_doff() { return 32 * d2_words<T>() + (T == T_2XSL ? 16 : 0); }
template <int T> __host__ __device__ constexpr int d2_chunk() { return d2_doff<T>() + 4; }

struct D2Raw {
    uint32_t w[6], sc, d;  // sc: T_2XSL's scales
};
// the slice's words; CG: past L1 (decode), else through the read-only path (the GEMMs)
template <int T, bool CG>
__device__ __forceinline__ void d2_load(const uint8_t* __restrict__ row, int i, D2Raw& r) {
    const uint8_t* c = row + (i >> 3) * d2_chunk<T>();
    const int l = i & 7;
    const uint32_t* wv = (const uint32_t*)c + l;
    const uint16_t *sp = (const uint16_t*)(c + 128) + l, *dp = (const uint16_t*)(c + d2_doff<T>()) + (l >> 2);
#pragma unroll
    for (int j = 0; j < d2_words<T>(); ++j) r.w[j] = CG ? i3_ldcg(wv + 8 * j) : __ldg(wv + 8 * j);
    if constexpr (T == T_2XSL) r.sc = CG ? i3_ldcg16(sp) : __ldg(sp);
    r.d = CG ? i3_ldcg16(dp) : __ldg(dp);
}
// group t (0-7) of 8 values: grid index (T_3XXL: two byte indices), sign field; nib(h): scale of the 16 values h (0-3)
template <int T>
__device__ __forceinline__ uint32_t d2_idx(const D2Raw& r, int t) {
    if constexpr (T == T_2XXL) return (r.w[2 * (t >> 2)] >> (8 * (t & 3))) & 255;
    else if constexpr (T == T_2XSL) return (r.w[t >> 1] >> (16 * (t & 1))) & 511;
    else if constexpr (T == T_2SL) {
        const int b = 10 * t, w = 2 + b / 32, s = b % 32;
        return (s <= 22 ? r.w[w] >> s : __funnelshift_r(r.w[w], r.w[w + 1], s)) & 1023;
    } else return (r.w[t >> 1] >> (16 * (t & 1))) & 0xffff;
}
template <int T>
__device__ __forceinline__ uint32_t d2_sgn(const D2Raw& r, int t) {
    if constexpr (T == T_2XXL) return (r.w[2 * (t >> 2) + 1] >> (7 * (t & 3))) & 127;
    else if constexpr (T == T_2XSL) return (r.w[t >> 1] >> (16 * (t & 1) + 9)) & 127;
    else if constexpr (T == T_2SL) return (r.w[t >> 2] >> (8 * (t & 3))) & 255;
    else return (r.w[4 + (t >> 2)] >> (7 * (t & 3))) & 127;
}
template <int T>
__device__ __forceinline__ float d2_scale(const D2Raw& r, int h) {
    uint32_t n;
    if constexpr (T == T_2XXL) n = r.w[2 * (h >> 1) + 1] >> 28;
    else if constexpr (T == T_2XSL) n = (r.sc >> (4 * h)) & 15;
    else if constexpr (T == T_2SL) n = (r.w[4] >> (16 + 4 * h)) & 15;
    else n = r.w[4 + (h >> 1)] >> 28;
    return __half2float(__ushort_as_half((unsigned short)r.d)) * (0.5f + n) * (T == T_3XXL ? 0.5f : 0.25f);
}
// the original type's grid and sign tables (g: grid, ks: ksigns), one 8-value group as grid bytes and sign byte
template <int T>
__device__ __forceinline__ void d2_group(const D2Raw& r, int t, const uint32_t* g, const uint8_t* ks, uint32_t& g0,
                                         uint32_t& g1, uint32_t& s) {
    const uint32_t ix = d2_idx<T>(r, t);
    if constexpr (T == T_3XXL) {
        g0 = g[ix & 255];
        g1 = g[ix >> 8];
    } else {
        const uint2 gv = ((const uint2*)g)[ix];
        g0 = gv.x;
        g1 = gv.y;
    }
    s = d2_sgn<T>(r, t);
    if constexpr (T != T_2SL) s = ks[s];
}
template <int T>
__device__ __forceinline__ void d2_dq8(const uint8_t* __restrict__ row, int sb, int j, float* v) {
    D2Raw r;
    d2_load<T, false>(row, 4 * sb + j / 8, r);
    const int t = j % 8;
    const float d = d2_scale<T>(r, t / 2);
    const uint32_t ix = d2_idx<T>(r, t);
    uint32_t g[2], s = d2_sgn<T>(r, t);
    if constexpr (T == T_3XXL) {
        g[0] = __ldg(iq3xxs_grid + (ix & 255));
        g[1] = __ldg(iq3xxs_grid + (ix >> 8));
    } else {
        const uint2* gt = T == T_2XXL ? (const uint2*)iq2xxs_grid : T == T_2XSL ? (const uint2*)iq2xs_grid : (const uint2*)iq2s_grid;
        const uint2 gv = __ldg(gt + ix);
        g[0] = gv.x;
        g[1] = gv.y;
    }
    if constexpr (T != T_2SL) s = __ldg(ksigns_iq2xs + s);
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = d * (uint8_t)(g[e / 4] >> (8 * (e % 4))) * ((s >> e) & 1 ? -1.f : 1.f);
}
#define D2_DQ8(T) \
    template <> __device__ __forceinline__ void dq8<T>(const uint8_t* __restrict__ row, int sb, int j, float* v) { d2_dq8<T>(row, sb, j, v); }
D2_DQ8(T_2XXL)
D2_DQ8(T_2XSL)
D2_DQ8(T_2SL)
D2_DQ8(T_3XXL)
#undef D2_DQ8

namespace {
// original rows (src) -> D2L rows (dst), one thread per slice
template <int T>
__global__ void k_pack_d2l(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, long nrows) {
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int ns = K / 64;
    if (n >= nrows * ns) return;
    const int i = (int)(n % ns), g = i % 4, l = i % 8;
    const size_t rb = (size_t)K / 256 * sb_bytes<T>();
    const uint8_t* b = src + (n / ns) * rb + (size_t)(i / 4) * sb_bytes<T>();
    uint8_t* c = dst + (n / ns) * rb + (size_t)(i / 8) * d2_chunk<T>();
    uint32_t w[6] = {0, 0, 0, 0, 0, 0};
    if constexpr (T == T_2XXL || T == T_2XSL) {
        const uint16_t* q = (const uint16_t*)(b + 2) + 8 * g;
        for (int j = 0; j < 4; ++j) w[j] = q[2 * j] | ((uint32_t)q[2 * j + 1] << 16);
        if constexpr (T == T_2XSL) ((uint16_t*)(c + 128))[l] = b[66 + 2 * g] | (b[67 + 2 * g] << 8);
    } else if constexpr (T == T_2SL) {
        const block_iq2_s* x = (const block_iq2_s*)b;
        for (int t = 0; t < 8; ++t) {
            const int ib = 2 * g + t / 4, il = t % 4, bit = 10 * t;
            const uint32_t ix = x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300);
            w[t / 4] |= (uint32_t)x->qs[QK_K / 8 + 4 * ib + il] << (8 * il);
            w[2 + bit / 32] |= ix << (bit % 32);
            if (bit % 32 > 22) w[3 + bit / 32] |= ix >> (32 - bit % 32);
        }
        w[4] |= (uint32_t)(x->scales[2 * g] | (x->scales[2 * g + 1] << 8)) << 16;
    } else {
        const uint16_t *q = (const uint16_t*)(b + 2) + 8 * g, *a = (const uint16_t*)(b + 66) + 4 * g;
        for (int j = 0; j < 4; ++j) w[j] = q[2 * j] | ((uint32_t)q[2 * j + 1] << 16);
        for (int j = 0; j < 2; ++j) w[4 + j] = a[2 * j] | ((uint32_t)a[2 * j + 1] << 16);
    }
    for (int j = 0; j < d2_words<T>(); ++j) ((uint32_t*)c)[8 * j + l] = w[j];
    if (g == 0) ((uint16_t*)(c + d2_doff<T>()))[l / 4] = *(const uint16_t*)b;
}
template <int T>
__global__ void k_check_d2l(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int K, long nrows, unsigned* bad) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = K / 8;
    if (t >= nrows * n8) return;
    const int k8 = (int)(t % n8);
    const size_t o = (size_t)(t / n8) * ((size_t)K / 256 * sb_bytes<T>());
    float va[8], vb[8];
    dq8<d2_src<T>()>(a + o, k8 / 32, k8 % 32, va);
    dq8<T>(b + o, k8 / 32, k8 % 32, vb);
    unsigned n = 0;
    for (int e = 0; e < 8; ++e) n += __float_as_uint(va[e]) != __float_as_uint(vb[e]);
    if (n) atomicAdd(bad, n);
}
}  // namespace

}  // namespace solo
