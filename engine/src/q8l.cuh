// Project Neo: decode kernels' building blocks for the Q8L layout (ls.cuh: per 256 values, 256 int8 quants then the 8
// fp16 scales of their 32-value blocks; same bytes as Q8_0).
//
// A 512-value chunk c of a row is read by one warp with one 16-byte load per lane: lane l takes values
// [512c + 16l, +16), i.e. bytes 16(l%16).. of super-block 2c + l/16, all inside the 32-value block (l%16)/2, so one
// scale per lane. A quant becomes a float with one PRMT (0x4B0000uu = 2^23 + u, u = q + 128) and one FADD (exact),
// then one FFMA with the activation; the lane's 16 products go into two accumulators, times the block scale once.
#pragma once
#include <cuda_fp16.h>

namespace neo {

__device__ __forceinline__ uint4 q8l_ld128(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t q8l_ld16(const uint8_t* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

struct Q8Lw {
    uint4 q;
    uint32_t d;
};

// lane's 16 quants + scale of chunk c (512 values) of a row; for K = 256 rows use c = 0 and half = 0 for all lanes
// (the caller then passes row pointers per half-warp)
__device__ __forceinline__ void q8l_load(const uint8_t* __restrict__ row, int c, int lane, Q8Lw& w) {
    const uint8_t* sb = row + (size_t)(2 * c + (lane >> 4)) * 272;
    w.q = q8l_ld128(sb + 16 * (lane & 15));
    w.d = q8l_ld16(sb + 256 + 2 * ((lane & 15) >> 1));
}
// same for a 256-value row read by a half-warp (lane & 15 picks the 16 values)
__device__ __forceinline__ void q8l_load256(const uint8_t* __restrict__ row, int lane, Q8Lw& w) {
    w.q = q8l_ld128(row + 16 * (lane & 15));
    w.d = q8l_ld16(row + 256 + 2 * ((lane & 15) >> 1));
}

// d * sum_k q_k x_k over the lane's 16 values
__device__ __forceinline__ float q8l_dot(const Q8Lw& w, const float (&x)[16]) {
    const uint32_t ws[4] = {w.q.x ^ 0x80808080u, w.q.y ^ 0x80808080u, w.q.z ^ 0x80808080u, w.q.w ^ 0x80808080u};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float q = __uint_as_float(__byte_perm(ws[k], 0x4B000000u, 0x7440 + i)) - 8388736.0f;
            if (i & 1) a1 = fmaf(q, x[4 * k + i], a1);
            else a0 = fmaf(q, x[4 * k + i], a0);
        }
    }
    return __half2float(__ushort_as_half((unsigned short)w.d)) * (a0 + a1);
}

// the lane's 16 activations of chunk c (or of a 256-value vector with c = 0, lanes 16-31 repeating lanes 0-15)
__device__ __forceinline__ void q8l_x(const float* __restrict__ x, int c, int lane, bool k256, float (&xv)[16]) {
    const float4* p = (const float4*)(x + (k256 ? 16 * (lane & 15) : 512 * c + 16 * lane));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = __ldg(p + i);
        xv[4 * i] = v.x;
        xv[4 * i + 1] = v.y;
        xv[4 * i + 2] = v.z;
        xv[4 * i + 3] = v.w;
    }
}

// 16 quants as fp16 pairs, exact: bytes u = quant + 128 under fp16 1024's upper bits are 1024 + u, minus 1152
__device__ __forceinline__ void q8l_h2(const uint4& q, half2 (&f)[8]) {
    const uint32_t v[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u}, cu = 0x64806480u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = __byte_perm(v[k >> 1], 0x64646464u, k & 1 ? 0x4342 : 0x4140);
        f[k] = __hsub2(*(const half2*)&b, *(const half2*)&cu);
    }
}
// a warp's 256 activations (8 a lane) as fp16 times a power of two, so that the largest lies in [16, 32) and 8 products with a quant
// stay below fp16's end; back: its inverse
__device__ __forceinline__ uint4 q8l_xh(const float4& a, const float4& b, float& back) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))), fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const int e = mx > 0.f && mx < INFINITY ? min(max(131 - (int)((__float_as_uint(mx) >> 23) & 255), -100), 100) : 0;  // 131 = 127 + 4
    const float sc = __uint_as_float((uint32_t)(127 + e) << 23);
    back = __uint_as_float((uint32_t)(127 - e) << 23);
    const half2 h0 = __floats2half2_rn(a.x * sc, a.y * sc), h1 = __floats2half2_rn(a.z * sc, a.w * sc), h2 = __floats2half2_rn(b.x * sc, b.y * sc),
                h3 = __floats2half2_rn(b.z * sc, b.w * sc);
    return make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1, *(const uint32_t*)&h2, *(const uint32_t*)&h3);
}
// sum of 16 products of a lane, 8 in each half
__device__ __forceinline__ float q8l_dot_h(const half2 (&f)[8], const uint4& a, const uint4& b) {
    const uint32_t x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    half2 t = __hmul2(f[0], *(const half2*)&x[0]);
#pragma unroll
    for (int k = 1; k < 8; ++k) t = __hfma2(f[k], *(const half2*)&x[k], t);
    return __low2float(t) + __high2float(t);
}
// reduce-scatter: 2 H values summed over the lanes that differ in bits O, O / 2, .., 1, each step leaving a lane half of them
template <int H, int O, int G>
__device__ __forceinline__ void rs_stage(float (&w)[G], int lane) {
    if constexpr (H >= 1 && O >= 1) {
        const bool up = lane & O;
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const float send = up ? w[i] : w[i + H], keep = up ? w[i + H] : w[i];
            w[i] = keep + __shfl_xor_sync(0xffffffffu, send, O);
        }
        rs_stage<H / 2, O / 2>(w, lane);
    }
}

__device__ __forceinline__ void sw_q8(const uint4& q, float (&f)[16]) {  // 16 quants, as q8l_dot makes them
    const uint32_t ws[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
#pragma unroll
    for (int k = 0; k < 16; ++k) f[k] = __uint_as_float(__byte_perm(ws[k / 4], 0x4B000000u, 0x7440 + k % 4)) - 8388736.0f;
}
// q8l_dot of one weight word with NT tokens' activations, the weight decoded once: xs[t][at + step i] = values 4 i .. 4 i + 3 of the lane's 16.
// Neighbouring lanes must read neighbouring addresses (at = lane): 64 bytes apart, as the values lie in memory, takes four times as long
template <int NT, int NP, class XS>
__device__ __forceinline__ void sw_dot(const Q8Lw& w, const XS& xs, int at, int step, float (&acc)[NP]) {
    float f[16];
    sw_q8(w.q, f);
    const float d = __half2float(__ushort_as_half((unsigned short)w.d));
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = xs[t][at + step * i];
            a0 = fmaf(f[4 * i], v.x, a0);
            a1 = fmaf(f[4 * i + 1], v.y, a1);
            a0 = fmaf(f[4 * i + 2], v.z, a0);
            a1 = fmaf(f[4 * i + 3], v.w, a1);
        }
        acc[t] += d * (a0 + a1);
    }
}
template <int NT> __host__ __device__ constexpr int sw_np1() { return NT == 1 ? 1 : NT <= 2 ? 2 : NT <= 4 ? 4 : NT <= 8 ? 8 : 16; }
template <int NT> __host__ __device__ constexpr int sw_np() { return NT <= 2 ? 2 : NT <= 4 ? 4 : NT <= 8 ? 8 : 16; }
// warp_sum of every token's value; the lanes 32 / NP * t .. get token t's
template <int NP, int O = 16>  // O: the first exchange (16: over the warp, 8: over each half)
__device__ __forceinline__ float sw_sum(float (&a)[NP], int lane) {
    rs_stage<NP / 2, O>(a, lane);
    float v = a[0];
#pragma unroll
    for (int o = O / NP; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}


}  // namespace neo
