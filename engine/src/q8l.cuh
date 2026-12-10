// Project Neo: decode kernels' building blocks for the Q8L layout (ls.cuh: per 256 values, 256 int8 quants then the 8
// fp16 scales of their 32-value blocks; same bytes as Q8_0).
//
// A 512-value chunk c of a row is read by one warp with one 16-byte load per lane: lane l takes values
// [512c + 16l, +16), i.e. bytes 16(l%16).. of super-block 2c + l/16, all inside the 32-value block (l%16)/2, so one
// scale per lane. A quant becomes a float with one PRMT (0x4B0000uu = 2^23 + u, u = q + 128) and one FADD (exact),
// then one FFMA with the activation; the lane's 16 products go into two accumulators, times the block scale once.
#pragma once

namespace solo {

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

}  // namespace solo
