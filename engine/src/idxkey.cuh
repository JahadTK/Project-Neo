// Project Neo: the pooled keys of the indexer (idx.cu): norm, rotation, storage. Also used by k_att_pre (ops.cu), whose blocks have twice the 128 threads these functions need: d is
// a thread's value, and a second half of a block that does the same work writes the same values
#pragma once
#include "mrope.cuh"
#include "pkfmt.h"
#include <cuda_fp16.h>
namespace neo {
namespace idxk {
constexpr int ID = 128;  // indexer head dim

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float bsum128(float v) {  // 128 threads
    __shared__ float sh[4];
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[(threadIdx.x >> 5) & 3] = v;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

// pooled keys: block b in group b / 1024 at pk + (b / 1024) * kst bytes (pkfmt.h). BITS: how they are stored
template <int BITS>
__device__ __forceinline__ const uint8_t* pk_at(const uint8_t* pk, int b, size_t kst) {
    return pk + (size_t)(b >> 10) * kst + (size_t)(b & 1023) * pk_key_bytes(BITS);
}
// 128 threads, one value each: the key of block b
template <int BITS>
__device__ __forceinline__ void pk_store(uint8_t* pk, int b, size_t kst, int d, float x) {
    uint8_t* k = (uint8_t*)pk_at<BITS>(pk, b, kst);
    if (BITS == 32) {
        ((float*)k)[d] = x;
    } else if (BITS == 16) {
        ((__half*)k)[d] = __float2half_rn(x);
    } else {  // the largest value becomes 127
        __shared__ float mx[4];
        float m = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        __syncthreads();
        if ((d & 31) == 0) mx[d >> 5] = m;
        __syncthreads();
        const float sc = fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3])) / 127.f;
        ((signed char*)k)[d] = sc > 0.f ? (signed char)rintf(x / sc) : 0;
        if (d == 0) *(float*)&pk[(size_t)(b >> 10) * kst + PK_SCALES + (size_t)(b & 1023) * 4] = sc;
    }
}

// the same, with the position of each pair taken from the token's four (see mrope_pos)
__device__ inline float norm_rope4(float x, const float* w, int d, const Pos4& p, const int* sect, float eps, float base, int n_rot) {
    __shared__ float buf[ID];
    const float ss = bsum128(x * x);
    x = (x * rsqrtf(ss / ID + eps)) * w[d];
    buf[d] = x;
    __syncthreads();
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d < half ? d : d - half;
        const float theta = (float)mrope_pos(p, i, sect) * powf(powf(base, -2.0f / n_rot), (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = buf[i], x1 = buf[i + half];
        x = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    __syncthreads();
    return x;
}
}  // namespace idxk
}  // namespace neo
