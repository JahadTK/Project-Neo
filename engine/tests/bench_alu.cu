// Project Neo microbenchmark: ALU cost of the inner dot product per weight on sm_60, data in registers (no memory):
//   fp32 path:  4-bit weight -> float via byte-permute + add, FMA with fp32 activation
//   int path:   4-bit weight and int8 activation -> 16-bit multiply-add into int32 (q8_1-style activations)
//   int2 path:  int8 activations pre-unpacked to int16 once, reused over 4 rows (the R rows of a warp)
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

__device__ __forceinline__ float bf_(uint32_t w, int i) { return __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7440 + i)); }

__global__ void k_fp32(const uint32_t* in, float* out, int iters) {
    uint32_t w0 = in[threadIdx.x], w1 = in[threadIdx.x + 32];
    float x[8];
    for (int i = 0; i < 8; ++i) x[i] = __uint_as_float(in[64 + i] | 0x3f000000u);
    float acc[4] = {0, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {  // 4 rows sharing x
            const uint32_t a = (w0 >> (r & 1) * 4) & 0x0F0F0F0Fu, b = (w1 >> (r >> 1) * 4) & 0x0F0F0F0Fu;
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s = fmaf(bf_(a, i) - 8388608.0f, x[i], s);
                s = fmaf(bf_(b, i) - 8388608.0f, x[i + 4], s);
            }
            acc[r] += s;
        }
        w0 = w0 * 1664525u + 1013904223u;
        w1 ^= w0;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}

__global__ void k_int(const uint32_t* in, float* out, int iters) {
    uint32_t w0 = in[threadIdx.x], w1 = in[threadIdx.x + 32];
    const uint32_t x0 = in[64], x1 = in[65];
    int acc[4] = {0, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t a = (w0 >> (r & 1) * 4) & 0x0F0F0F0Fu, b = (w1 >> (r >> 1) * 4) & 0x0F0F0F0Fu;
            int s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s += (int)(short)((a >> 8 * i) & 0xFF) * (int)(short)(int8_t)(x0 >> 8 * i);
                s += (int)(short)((b >> 8 * i) & 0xFF) * (int)(short)(int8_t)(x1 >> 8 * i);
            }
            acc[r] += s;
        }
        w0 = w0 * 1664525u + 1013904223u;
        w1 ^= w0;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = (float)(acc[0] + acc[1] + acc[2] + acc[3]);
}

__global__ void k_int2(const uint32_t* in, float* out, int iters) {
    uint32_t w0 = in[threadIdx.x], w1 = in[threadIdx.x + 32];
    short xs[8];
    for (int i = 0; i < 4; ++i) {
        xs[i] = (int8_t)(in[64] >> 8 * i);
        xs[i + 4] = (int8_t)(in[65] >> 8 * i);
    }
    int acc[4] = {0, 0, 0, 0};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t a = (w0 >> (r & 1) * 4) & 0x0F0F0F0Fu, b = (w1 >> (r >> 1) * 4) & 0x0F0F0F0Fu;
            int s = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s += (int)(short)__byte_perm(a, 0, 0x4440 + i) * xs[i];
                s += (int)(short)__byte_perm(b, 0, 0x4440 + i) * xs[i + 4];
            }
            acc[r] += s;
        }
        w0 = w0 * 1664525u + 1013904223u;
        w1 ^= w0;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = (float)(acc[0] + acc[1] + acc[2] + acc[3]);
}

int main() {
    uint32_t* in;
    float* out;
    cudaMalloc(&in, 1024);
    cudaMalloc(&out, 56 * 64 * 256 * 4);
    cudaMemset(in, 0x37, 1024);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int iters = 4096, blocks = 56 * 16, thr = 256;
    const double weights = (double)blocks * thr * iters * 4 * 8;
    for (int rep = 0; rep < 2; ++rep) {
        float ms;
        k_fp32<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(a);
        k_fp32<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        printf("fp32 path : %.1f G weights/s\n", weights / ms / 1e6);
        k_int<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(a);
        k_int<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        printf("int path  : %.1f G weights/s\n", weights / ms / 1e6);
        k_int2<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(a);
        k_int2<<<blocks, thr>>>(in, out, iters);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        cudaEventElapsedTime(&ms, a, b);
        printf("int2 path : %.1f G weights/s\n", weights / ms / 1e6);
    }
    return 0;
}
