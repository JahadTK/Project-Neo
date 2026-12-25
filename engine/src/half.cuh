// Project Neo: the IQ2 / IQ3 expert halves of two cards (duo.h), rows of 256 values: the "down" matrices, re-arranged at load (same values,
// every row checked). The one-card layouts (d2l.cuh, i3l.cuh) need rows of 512 or 2048. Included by dequant.cuh after d2l.cuh.
//
// The type of a half is that of the one-card layout + 100. A row has 4 slices of 64 values, and each slice's first 16 bytes lie together, so
// 4 lanes read 64 bytes with one 16-byte load each. A row takes the bytes it had (the file's, rounded up to 16):
//   bytes 0-63: words 0-3 of slice l at 16 l (the words of d2l.cuh; I3L: the index stream);
//   T_2XXL: 64 the fp16 d.   T_2XSL: 64 + 2 l the scales, 72 d.   T_2SL: 64 + 4 l word 4, 80 d.   T_3XXL: 64 + 8 l words 4 and 5, 96 d;
//   I3L: 64 + 8 l the two sign words, 96 + 2 l the end of the index stream, 104 + l the scales, 108 d.
#pragma once

namespace neo {

constexpr int T_HALF = 100;
template <int T> __host__ __device__ constexpr bool h_type() { return T >= 200; }
template <int T> __host__ __device__ constexpr int h_base() { return T >= 200 ? T - T_HALF : T; }
// of the base type: a row's bytes, and where d is
template <int T> __host__ __device__ constexpr int h_rb() { return T == T_2XXL || T == T_2XSL ? 80 : T == T_2SL ? 96 : 112; }
template <int T> __host__ __device__ constexpr int h_doff() { return T == T_2XXL ? 64 : T == T_2XSL ? 72 : T == T_2SL ? 80 : T == T_3XXL ? 96 : 108; }

__device__ __forceinline__ uint4 h_cg128(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 h_cg64(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
// slice l of a row, past L1
template <int T>
__device__ __forceinline__ void h_load(const uint8_t* __restrict__ row, int l, D2Raw& r) {
    const uint4 a = h_cg128(row + 16 * l);
    r.w[0] = a.x, r.w[1] = a.y, r.w[2] = a.z, r.w[3] = a.w;
    if constexpr (T == T_2XSL) r.sc = i3_ldcg16((const uint16_t*)(row + 64) + l);
    if constexpr (T == T_2SL) r.w[4] = i3_ldcg((const uint32_t*)(row + 64) + l);
    if constexpr (T == T_3XXL) {
        const uint2 b = h_cg64(row + 64 + 8 * l);
        r.w[4] = b.x, r.w[5] = b.y;
    }
    r.d = i3_ldcg16((const uint16_t*)(row + h_doff<T>()));
}
__device__ __forceinline__ void h_load(const uint8_t* __restrict__ row, int l, I3Slice& s) {
    const uint4 a = h_cg128(row + 16 * l);
    s.w[0] = a.x, s.w[1] = a.y, s.w[2] = a.z, s.w[3] = a.w;
    const uint2 b = h_cg64(row + 64 + 8 * l);
    s.s0 = b.x, s.s1 = b.y;
    s.w[4] = i3_ldcg16((const uint16_t*)(row + 96) + l), s.w[5] = 0;
    s.sc = i3_ldcg8(row + 104 + l);
    s.d = i3_ldcg16((const uint16_t*)(row + 108));
}

namespace {
// a slice's words from the file's block of 256 values: b the block, g the slice (0-3); w[6], and x: scales (T_2XSL), or for I3L the stream's
// end | scales << 16
template <int T>
__device__ __forceinline__ void h_words(const uint8_t* __restrict__ b, int g, uint32_t (&w)[6], uint32_t& x) {
    for (int j = 0; j < 6; ++j) w[j] = 0;
    x = 0;
    if constexpr (T == T_2XXL || T == T_2XSL) {
        const uint16_t* q = (const uint16_t*)(b + 2) + 8 * g;
        for (int j = 0; j < 4; ++j) w[j] = q[2 * j] | ((uint32_t)q[2 * j + 1] << 16);
        if constexpr (T == T_2XSL) x = b[66 + 2 * g] | (b[67 + 2 * g] << 8);
    } else if constexpr (T == T_2SL) {
        const block_iq2_s* s = (const block_iq2_s*)b;
        for (int t = 0; t < 8; ++t) {
            const int ib = 2 * g + t / 4, il = t % 4, bit = 10 * t;
            const uint32_t ix = s->qs[4 * ib + il] | ((s->qh[ib] << (8 - 2 * il)) & 0x300);
            w[t / 4] |= (uint32_t)s->qs[QK_K / 8 + 4 * ib + il] << (8 * il);
            w[2 + bit / 32] |= ix << (bit % 32);
            if (bit % 32 > 22) w[3 + bit / 32] |= ix >> (32 - bit % 32);
        }
        w[4] |= (uint32_t)(s->scales[2 * g] | (s->scales[2 * g + 1] << 8)) << 16;
    } else if constexpr (T == T_3XXL) {
        const uint16_t *q = (const uint16_t*)(b + 2) + 8 * g, *a = (const uint16_t*)(b + 66) + 4 * g;
        for (int j = 0; j < 4; ++j) w[j] = q[2 * j] | ((uint32_t)q[2 * j + 1] << 16);
        for (int j = 0; j < 2; ++j) w[4 + j] = a[2 * j] | ((uint32_t)a[2 * j + 1] << 16);
    } else {  // IQ3_S, as k_pack_i3l
        const uint8_t *qs = b + 2, *qh = b + 66, *sg = b + 74, *scl = b + 106;
        uint32_t st[5] = {0, 0, 0, 0, 0};
        for (int j = 0; j < 16; ++j) {
            const int ib = 2 * g + j / 8, l2 = j % 8, bit = 9 * j;
            const uint32_t idx = qs[8 * ib + l2] | (((qh[ib] >> l2) & 1) << 8);
            st[bit / 32] |= idx << (bit % 32);
            if (bit % 32 > 23) st[bit / 32 + 1] |= idx >> (32 - bit % 32);
            for (int k = 0; k < 4; ++k) w[4 + j / 8] |= (uint32_t)((sg[4 * ib + l2 / 2] >> ((l2 % 2) * 4 + k)) & 1) << (8 * k + 7 - j % 8);
        }
        for (int j = 0; j < 4; ++j) w[j] = st[j];
        x = (st[4] & 0xffff) | ((uint32_t)scl[g] << 16);
    }
}
// rows of rb bytes with the file's block (src) -> the same rows re-arranged; one thread a slice
template <int T>
__global__ void k_pack_half(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, long nrows) {
    const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= nrows * 4) return;
    const int l = (int)(n % 4);
    const uint8_t* b = src + (n / 4) * h_rb<T>();
    uint8_t* c = dst + (n / 4) * h_rb<T>();
    uint32_t w[6], x;
    h_words<T>(b, l, w, x);
    *(uint4*)(c + 16 * l) = make_uint4(w[0], w[1], w[2], w[3]);
    if constexpr (T == T_2XSL) ((uint16_t*)(c + 64))[l] = (uint16_t)x;
    if constexpr (T == T_2SL) ((uint32_t*)(c + 64))[l] = w[4];
    if constexpr (T == T_3XXL || T == T_I3L8) ((uint2*)(c + 64))[l] = make_uint2(w[4], w[5]);
    if constexpr (T == T_I3L8) ((uint16_t*)(c + 96))[l] = (uint16_t)x, c[104 + l] = (uint8_t)(x >> 16);
    if (l == 0) *(uint16_t*)(c + h_doff<T>()) = *(const uint16_t*)b;
}
// values 8 j .. 8 j + 7 of a row
template <int T>
__device__ __forceinline__ void h_dq8(const uint8_t* __restrict__ row, int j, float* v) {
    if constexpr (T == T_I3L8) {
        I3Slice s;
        h_load(row, j / 8, s);
        const int j8 = j % 8;
        const float d = __half2float(__ushort_as_half((unsigned short)s.d)) * (1 + 2 * ((s.sc >> (4 * (j8 / 4))) & 0xf));
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * j8 + h, bit = 9 * t;
            const uint32_t idx = (uint32_t)((((uint64_t)s.w[bit / 32 + 1] << 32) | s.w[bit / 32]) >> (bit % 32)) & 511, gv = __ldg(iq3s_grid + idx);
            for (int k = 0; k < 4; ++k) v[4 * h + k] = d * (uint8_t)(gv >> (8 * k)) * (((t < 8 ? s.s0 : s.s1) >> (8 * k + 7 - t % 8)) & 1 ? -1.f : 1.f);
        }
    } else {
        D2Raw r;
        h_load<T>(row, j / 8, r);
        const int t = j % 8;
        const float d = d2_scale<T>(r, t / 2);
        const uint32_t ix = d2_idx<T>(r, t);
        uint32_t g[2], s = d2_sgn<T>(r, t);
        if constexpr (T == T_3XXL) {
            g[0] = __ldg(iq3xxs_grid + (ix & 255)), g[1] = __ldg(iq3xxs_grid + (ix >> 8));
        } else {
            const uint2* gt = T == T_2XXL ? (const uint2*)iq2xxs_grid : T == T_2XSL ? (const uint2*)iq2xs_grid : (const uint2*)iq2s_grid;
            const uint2 gv = __ldg(gt + ix);
            g[0] = gv.x, g[1] = gv.y;
        }
        if constexpr (T != T_2SL) s = __ldg(ksigns_iq2xs + s);
        for (int e = 0; e < 8; ++e) v[e] = d * (uint8_t)(g[e / 4] >> (8 * (e % 4))) * ((s >> e) & 1 ? -1.f : 1.f);
    }
}
template <int T>
__global__ void k_check_half(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, long nrows, unsigned* bad) {
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nrows * 32) return;
    const size_t o = (size_t)(t / 32) * h_rb<T>();
    constexpr int SRC = T == T_I3L8 ? (int)T_IQ3_S : d2_src<T>();
    float va[8], vb[8];
    dq8<SRC>(a + o, 0, (int)(t % 32), va);
    h_dq8<T>(b + o, (int)(t % 32), vb);
    unsigned n = 0;
    for (int e = 0; e < 8; ++e) n += __float_as_uint(va[e]) != __float_as_uint(vb[e]);
    if (n) atomicAdd(bad, n);
}
}  // namespace

}  // namespace neo
