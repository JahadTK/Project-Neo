// Project Neo: a lane's 64 weights of an IQ2 / IQ3 expert half as fp16 pairs times its activations (halfk.cuh, exhalf.cuh), inside their namespaces
#pragma once
constexpr int HK_NW = 12, HK_M = 256;

template <int T> struct HkRaw { using type = D2Raw; };
template <> struct HkRaw<T_I3L8> { using type = I3Slice; };
template <int T> __host__ __device__ constexpr int hk_gw() { return T == T_I3L8 ? 512 : qtab_grid_words<T>(); }

// 8 values (group t of a slice) as 4 fp16 pairs v 2^-24, in the order kqwin.cuh stages activations: 0 and 2, 1 and 3, 4 and 6, 5 and 7
template <int T, class R>
__device__ __forceinline__ void hk_group(const R& r, int t, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, uint32_t (&f)[4]) {
    uint2 g, m;
    if constexpr (T == T_I3L8) {
        g.x = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r.w, 18 * t - 2) & 0x7FCu));
        g.y = *(const uint32_t*)((const uint8_t*)gT + (i3_win(r.w, 18 * t + 7) & 0x7FCu));
        const uint32_t s = t < 4 ? r.s0 : r.s1;
        m.x = s << (2 * (t % 4)), m.y = s << (2 * (t % 4) + 1);  // the sign of value k at bit 8 k + 7
    } else {
        const uint32_t ix = d2_idx<T>(r, t);
        if constexpr (T == T_3XXL) g = make_uint2(gT[ix & 255], gT[ix >> 8]);
        else g = ((const uint2*)gT)[ix];
        m = sm8[d2_sgn<T>(r, t)];
    }
    f[0] = (g.x & 0x00ff00ffu) | ((m.x << 8) & 0x80008000u), f[1] = ((g.x >> 8) & 0x00ff00ffu) | (m.x & 0x80008000u);
    f[2] = (g.y & 0x00ff00ffu) | ((m.y << 8) & 0x80008000u), f[3] = ((g.y >> 8) & 0x00ff00ffu) | (m.y & 0x80008000u);
}
template <int T, class R>
__device__ __forceinline__ float hk_scale(const R& r, int t) {
    if constexpr (T == T_I3L8) return __half2float(__ushort_as_half((unsigned short)r.d)) * (float)(1 + 2 * ((r.sc >> (t & 4)) & 15));
    else return d2_scale<T>(r, t / 2);
}
// a lane's 64 values against NC columns, as kw_slice: xs from entry e on, inverse scales xi
template <int T, int NC, class R, int KC, int NS, int NX>
__device__ __forceinline__ void hk_slice(const R& r, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, int e, const uint4 (&xs)[KC][NS],
                                         const float (&xi)[KC][NX], float (&acc)[NC]) {
    constexpr int GS = T == T_2XSL || T == T_2SL ? 2 : 4;  // groups a scale
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.f;
#pragma unroll
    for (int b = 0; b < 8; b += GS) {
        half2 a[NC];
#pragma unroll
        for (int t = b; t < b + GS; ++t) {
            uint32_t f[4];
            hk_group<T>(r, t, gT, sm8, f);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 v = xs[c][t * (NS / 8) + e / 8];
                a[c] = t == b ? __hmul2(*(const half2*)&f[0], *(const half2*)&v.x) : __hfma2(*(const half2*)&f[0], *(const half2*)&v.x, a[c]);
                a[c] = __hfma2(*(const half2*)&f[1], *(const half2*)&v.y, a[c]);
                a[c] = __hfma2(*(const half2*)&f[2], *(const half2*)&v.z, a[c]);
                a[c] = __hfma2(*(const half2*)&f[3], *(const half2*)&v.w, a[c]);
            }
        }
        const float d = hk_scale<T>(r, b);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += (__low2float(a[c]) + __high2float(a[c])) * (d * xi[c][e / 32]);
    }
}
// a warp stages 256 activations: kw_stage without the sums, which only the K-quants need
template <int KC, int NS, int NX>
__device__ __forceinline__ void hk_stage_v(const float4& a, const float4& b, int lane, int c, int h, uint4 (&xs)[KC][NS], float (&xi)[KC][NX]) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = mx > 0.f && mx < INFINITY ? min(max(141 - (int)((__float_as_uint(mx) >> 23) & 255), -90), 90) : 0;
    const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
    const half2 h0 = __floats2half2_rn(a.x * sc, a.z * sc), h1 = __floats2half2_rn(a.y * sc, a.w * sc), h2 = __floats2half2_rn(b.x * sc, b.z * sc),
                h3 = __floats2half2_rn(b.y * sc, b.w * sc);
    xs[c][kw_at<NS>(32 * h + lane)] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    if (lane == 0) xi[c][h] = __uint_as_float((uint32_t)(127 + 24 - e) << 23);
}
template <int KC, int NS, int NX>
__device__ __forceinline__ void hk_stage(const float* p, int lane, int c, int h, uint4 (&xs)[KC][NS], float (&xi)[KC][NX]) {
    hk_stage_v(__ldg((const float4*)(p + 8 * lane)), __ldg((const float4*)(p + 8 * lane) + 1), lane, c, h, xs, xi);
}
// slice `lane` of a gate/up row in the one-card layout
template <int T, class R>
__device__ __forceinline__ void hk_load_gu(const uint8_t* __restrict__ row, int lane, R& r) {
    if constexpr (T == T_I3L8) i3l_load<8>(row + (lane >> 3) * 220, lane & 7, r);
    else d2_load<T, true>(row, lane, r);
}
template <int T, class R>
__device__ __forceinline__ void hk_load_dn(const uint8_t* __restrict__ row, int l, R& r) {
    if constexpr (T == T_I3L8) h_load(row, l, r);
    else h_load<T>(row, l, r);
}
template <int T> __host__ __device__ constexpr int hk_rb() { return 8 * (T == T_I3L8 ? 110 : sb_bytes<T>()); }
template <int T>
__device__ __forceinline__ void hk_tables(uint32_t* gT, uint2* sm8) {
    if constexpr (T == T_I3L8) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) gT[i] = iq3s_grid[i];
    } else {
        for (int i = threadIdx.x; i < hk_gw<T>(); i += blockDim.x) gT[i] = __ldg(qtab_grid_src<T>() + i);
        xd_mask_load<d2_src<T>()>(sm8);
    }
}
