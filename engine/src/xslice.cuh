// Project Neo: a lane's 64 weights of the small expert formats (i3l.cuh, d2l.cuh) times its activations, used by ops.cu and exlow.cu, inside their namespaces
#pragma once
// 16 groups of 4 values of one I3L slice times xv(j); two sums for the two 32-value halves
template <class XF>
__device__ __forceinline__ void xe_slice2(const I3Slice& s, const uint32_t* __restrict__ gT, XF xv, float& a0, float& a1) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 x = xv(j);
        const uint32_t off = i3_win(s.w, 9 * j - 2) & 0x7FCu;
        const uint32_t g = *(const uint32_t*)((const uint8_t*)gT + off);
        const uint32_t m = ((j < 8 ? s.s0 : s.s1) << (j % 8)) & 0x80808080u;  // sign of value 4j+k at bit 8k+7
        float& a = j < 8 ? a0 : a1;
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x4880)), x.x, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x5881)), x.y, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x6882)), x.z, a);
        a = fmaf(__uint_as_float(i3l_prmt(g, m, 0x7883)), x.w, a);
    }
}
__device__ __forceinline__ float xe_scale2(const I3Slice& s, float a0, float a1) {
    const float d = __half2float(__ushort_as_half((unsigned short)s.d));
    return d * (float)(1 + 2 * (s.sc & 15)) * a0 + d * (float)(1 + 2 * (s.sc >> 4)) * a1;
}

template <int T> __host__ __device__ constexpr bool xd_type() {
    return T == T_IQ2_XXS || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ3_XXS;
}
__device__ __forceinline__ uint32_t xd_spread4(uint32_t v) {
    return ((v & 1) << 7) | ((v & 2) << 14) | ((v & 4) << 21) | ((v & 8) << 28);
}
template <int T> __device__ __forceinline__ void xd_mask_load(uint2* sm8) {
    constexpr int N = T == T_IQ2_S ? 256 : 128;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const uint32_t b = T == T_IQ2_S ? (uint32_t)i : (uint32_t)ksigns_iq2xs[i];
        sm8[i] = make_uint2(xd_spread4(b & 15), xd_spread4(b >> 4));
    }
}
// the 8 groups of slice r times xv(j) (j = 0-15: 4 activations each): sum of scale * (sum of the group's products)
template <int T, class XF>
__device__ __forceinline__ float xf_slice(const D2Raw& r, const uint32_t* __restrict__ gT, const uint2* __restrict__ sm8, XF xv) {
    constexpr int GS = (T == T_2XXL || T == T_3XXL) ? 4 : 2;  // groups per scale
    float s = 0.f;
#pragma unroll
    for (int b = 0; b < 8; b += GS) {
        float a = 0.f;
#pragma unroll
        for (int t = b; t < b + GS; ++t) {
            const uint32_t ix = d2_idx<T>(r, t);
            uint2 g;
            if constexpr (T == T_3XXL) g = make_uint2(gT[ix & 255], gT[ix >> 8]);
            else g = ((const uint2*)gT)[ix];
            const uint2 m = sm8[d2_sgn<T>(r, t)];
            const float4 p = xv(2 * t), q = xv(2 * t + 1);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x4880)), p.x, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x5881)), p.y, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x6882)), p.z, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.x, m.x, 0x7883)), p.w, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x4880)), q.x, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x5881)), q.y, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x6882)), q.z, a);
            a = fmaf(__uint_as_float(i3l_prmt(g.y, m.y, 0x7883)), q.w, a);
        }
        s = fmaf(d2_scale<T>(r, b / 2), a, s);
    }
    return s;
}

