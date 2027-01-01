// What the boundary between two launches costs: a chain of launches whose blocks each work W us, against one launch whose blocks go on to the next piece as soon as (a) all blocks, (b) nobody, is done.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "warm.h"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s\n", cudaGetErrorString(e_)); exit(1); } } while (0)
constexpr int B = 56, P = 40;
__device__ __forceinline__ void work(int us10, int seed, float* sink) {  // busy for a given time: products on every lane
    const long long t0 = clock64();
    float a = seed, b = 1.0001f;
    while (clock64() - t0 < us10 * 133ll) {
#pragma unroll
        for (int i = 0; i < 16; ++i) a = a * b + .5f;
    }
    if (a == 12345.f) *sink = a;
}
template <int REG>  // REG: registers in use, as the engine's kernels have them
__global__ void __launch_bounds__(512, 1) k_one(int us10, int jitter, float* sink) {
    __shared__ char sh[32768];
    sh[threadIdx.x] = (char)us10;
    __syncthreads();
    work(us10 + (blockIdx.x * 37 % B) * jitter / B, sh[(threadIdx.x + 1) & 511], sink);
}
template <int MODE>
__global__ void __launch_bounds__(512, 1) k_all(int us10, int jitter, int pieces, unsigned* flags, unsigned base, float* sink) {
    __shared__ char sh[32768];
    sh[threadIdx.x] = (char)us10;
    __syncthreads();
    for (int p = 0; p < pieces; ++p) {
        work(us10 + ((blockIdx.x * 37 + p * 11) % B) * jitter / B, sh[(threadIdx.x + 1) & 511], sink);
        __syncthreads();
        if (MODE == 0) continue;
        if (threadIdx.x == 0) flags[(size_t)p * 64 + blockIdx.x] = base + p;
        if (threadIdx.x < B) {
            unsigned v;
            do asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(flags + (size_t)p * 64 + threadIdx.x));
            while (v != base + p);
        }
        __syncthreads();
    }
}
int main() {
    float* sink; unsigned* fl; cudaStream_t st;
    CK(cudaMalloc(&sink, 64)); CK(cudaMalloc(&fl, P * 64 * 4)); CK(cudaMemset(fl, 0, P * 64 * 4)); CK(cudaStreamCreate(&st));
    warm_up(3);
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    unsigned base = 1;
    for (int jit : {0, 30})
        for (int us10 : {50, 150}) {
            float r[3] = {1e9, 1e9, 1e9};
            for (int k = 0; k < 40; ++k)
                for (int m = 0; m < 3; ++m) {
                    CK(cudaEventRecord(a, st));
                    if (m == 0) for (int p = 0; p < P; ++p) k_one<0><<<B, 512, 0, st>>>(us10, jit, sink);
                    else if (m == 1) k_all<1><<<B, 512, 0, st>>>(us10, jit, P, fl, base, sink), base += P;
                    else k_all<0><<<B, 512, 0, st>>>(us10, jit, P, fl, base, sink);
                    CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
                    float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms * 1e3f / P < r[m]) r[m] = ms * 1e3f / P;
                }
            printf("blocks work %.1f us (+0..%.1f): a piece takes %.2f us as launches, %.2f in one launch where all wait for all, %.2f without waiting\n", us10 / 10., jit / 10., r[0], r[1], r[2]);
        }
}
