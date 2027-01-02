// Project Neo: a lane's 64 weights of Q4_K, Q5_K, Q6_K in the file's layout times its activations, fp32 (kq.cuh, exwhole.cu), inside their namespaces
#pragma once
template <int T> __host__ __device__ constexpr bool kq_type() { return T == T_Q4_K || T == T_Q5_K || T == T_Q6_K; }
template <int T> __host__ __device__ constexpr int kq_ng() { return T == T_Q6_K ? 4 : 2; }  // groups with their own scale per slice

template <int T> struct KqRaw {
    uint4 q[T == T_Q6_K ? 4 : 2];
    uint4 h[T == T_Q4_K ? 1 : 2];  // high bits
    uint4 s;                       // Q4_K, Q5_K: d, dmin, scales; Q6_K: .x the slice's 4 scales, .y d
};
template <int T> __device__ __forceinline__ void kq_load(const uint8_t* __restrict__ b, int g, KqRaw<T>& r) {
    if constexpr (T == T_Q6_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = q8l_ld128(b + 64 * (g >> 1) + 16 * k);
#pragma unroll
        for (int k = 0; k < 2; ++k) r.h[k] = q8l_ld128(b + 128 + 32 * (g >> 1) + 16 * k);
        r.s.x = ls_ldcg((const uint32_t*)(b + 192) + g);
        r.s.y = ls_ldcg16((const uint16_t*)(b + 208));
    } else {
        r.s = q8l_ld128(b);
        constexpr int Q0 = T == T_Q4_K ? 16 : 48;
#pragma unroll
        for (int k = 0; k < 2; ++k) r.q[k] = q8l_ld128(b + Q0 + 32 * g + 16 * k);
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 2; ++k) r.h[k] = q8l_ld128(b + 16 + 16 * k);
        }
    }
}
__device__ __forceinline__ uint32_t kq_w(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// slice g: xv(j) its 16 groups of 4 activations, sx its kq_ng sums (in the products' scale)
template <int T, class XF>
__device__ __forceinline__ float kq_slice(const KqRaw<T>& r, int g, XF xv, const float (&sx)[kq_ng<T>()]) {
    constexpr int NG = kq_ng<T>(), JG = 16 / NG;
    float d[NG], m[NG];
    if constexpr (T == T_Q6_K) {
        const float d0 = __half2float(__ushort_as_half((unsigned short)r.s.y));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d[k] = d0 * (float)(int8_t)(r.s.x >> (8 * k));
            m[k] = 32.0f * d[k];
        }
    } else {
        const float da = __half2float(__ushort_as_half((unsigned short)(r.s.x & 0xffff))), dm = __half2float(__ushort_as_half((unsigned short)(r.s.x >> 16)));
        const uint32_t u0 = r.s.y, u1 = r.s.z, u2 = r.s.w;
        const uint32_t sc = g < 2 ? u0 & 0x3f3f3f3fu : (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
        const uint32_t mn = g < 2 ? u1 & 0x3f3f3f3fu : ((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u);
        const int sh = 16 * (g & 1);
        d[0] = da * (float)((sc >> sh) & 63); d[1] = da * (float)((sc >> (sh + 8)) & 63);
        m[0] = dm * (float)((mn >> sh) & 63); m[1] = dm * (float)((mn >> (sh + 8)) & 63);
    }
    float out = 0.f;
#pragma unroll
    for (int k = 0; k < NG; ++k) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int j = k * JG; j < (k + 1) * JG; ++j) {
            const int hf = j / 8, jj = j % 8;
            uint32_t w, mk = 0xffu;
            if constexpr (T == T_Q4_K) {
                w = kq_w(r.q[jj / 4], jj % 4);
                mk = hf ? 0xf0u : 0x0fu;
            } else if constexpr (T == T_Q5_K) {
                w = ((kq_w(r.q[jj / 4], jj % 4) >> (4 * hf)) & 0x0f0f0f0fu) | (((kq_w(r.h[jj / 4], jj % 4) >> (2 * g + hf)) & 0x01010101u) << 4);
            } else {
                w = ((kq_w(r.q[j / 4], j % 4) >> (4 * (g & 1))) & 0x0f0f0f0fu) |
                    (((kq_w(r.h[jj / 4], jj % 4) >> (4 * (g & 1) + 2 * hf)) & 0x03030303u) << 4);
            }
            const float4 x = xv(j);
            a0 = fmaf(__uint_as_float(w & mk), x.x, a0);
            a1 = fmaf(__uint_as_float(w & (mk << 8)), x.y, a1);
            a2 = fmaf(__uint_as_float(w & (mk << 16)), x.z, a2);
            a0 = fmaf(__uint_as_float((w >> 24) & mk), x.w, a0);
        }
        float a = a0 + (a1 * 0x1p-8f + a2 * 0x1p-16f);
        if (T == T_Q4_K && k) a *= 0x1p-4f;
        out = fmaf(d[k], a, out) - m[k] * sx[k];
    }
    return out;
}

