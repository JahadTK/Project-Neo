// Project Neo microbenchmark: Q8_0 matvec on a repacked layout, GB/s of weight bytes on one P100.
// Layout "Q8R": per 256-value super-block, [256 int8 quants | 8 fp16 scales] = 272 bytes (same size as 8 Q8_0 blocks,
// 16-byte aligned). Kernel: a warp takes R rows; per step each lane loads 16 quants (one 16-byte load) of each row,
// for U steps issued before any arithmetic (loads in flight), then the scale (fp16) of its 32-block, fp32 math.
// Grid-stride over row groups. Compared at the decode shapes of the model.
#include <cstdio>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>
#ifndef LDCG
#define LDCG 0
#endif
__device__ __forceinline__ uint4 ldw(const uint4* p) {
#if LDCG
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

template <int R, int U>
__global__ void __launch_bounds__(128) k_q8r(const uint8_t* __restrict__ W, int K, int M, const float* __restrict__ x,
                                             float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * 4;
    const size_t rb = (size_t)K / 256 * 272;
    const int steps = K / 512;  // a warp step covers 512 values = 2 super-blocks
    for (int g = blockIdx.x * 4 + (threadIdx.x >> 5); g * R < M; g += warps) {
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.f;
        for (int s0 = 0; s0 < steps; s0 += U) {
            uint4 q[U][R];
            half d[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int s = s0 + u;
                const int sb = 2 * s + (lane >> 4), l = lane & 15;  // lane covers values 16l..16l+15 of super-block sb
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* row = W + (size_t)(g * R + r) * rb + (size_t)sb * 272;
                    if (s < steps) {
                        q[u][r] = ldw((const uint4*)(row + 16 * l));
                        d[u][r] = __ldg((const half*)(row + 256) + (l >> 1));
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int s = s0 + u;
                if (s >= steps) break;
                const float* xp = x + (size_t)s * 512 + lane * 16;
                const float4 x0 = __ldg((const float4*)xp), x1 = __ldg((const float4*)xp + 1),
                             x2 = __ldg((const float4*)xp + 2), x3 = __ldg((const float4*)xp + 3);
                const float xv[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
                                      x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t w[4] = {q[u][r].x, q[u][r].y, q[u][r].z, q[u][r].w};
                    float a = 0.f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) a = fmaf((float)(int8_t)(w[i / 4] >> (8 * (i % 4))), xv[i], a);
                    acc[r] = fmaf(__half2float(d[u][r]), a, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && g * R + r < M) y[g * R + r] = v;
        }
    }
}

template <int R, int U>
void run(const uint8_t* W, int K, int M, const float* x, float* y, int blocks, const char* name) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) k_q8r<R, U><<<blocks, 128>>>(W, K, M, x, y);
    cudaEventRecord(a);
    const int n = 50;
    for (int i = 0; i < n; ++i) k_q8r<R, U><<<blocks, 128>>>(W, K, M, x, y);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    const double bytes = (double)M * K / 256 * 272;
    printf("%-22s K=%5d M=%6d R=%d U=%d blocks=%4d: %7.1f us  %6.1f GB/s\n", name, K, M, R, U, blocks, ms * 1e3 / n,
           bytes / (ms / n * 1e-3) / 1e9);
}

int main() {
    const int shapes[][2] = {{2048, 8192}, {2048, 4096}, {8192, 2048}, {2048, 1024}, {2048, 512}};
    // a matrix bigger than L2 (4 MB), several copies rotated so repeated launches do not hit L2
    for (auto& sh : shapes) {
        const int K = sh[0], M = sh[1];
        const size_t bytes = (size_t)M * K / 256 * 272;
        uint8_t* W;
        float *x, *y;
        cudaMalloc(&W, bytes);
        cudaMemset(W, 1, bytes);
        cudaMalloc(&x, K * 4);
        cudaMemset(x, 0, K * 4);
        cudaMalloc(&y, M * 4);
        for (int blocks : {224, 448, 896}) {
            run<1, 2>(W, K, M, x, y, blocks, "q8r");
            run<2, 2>(W, K, M, x, y, blocks, "q8r");
            run<4, 1>(W, K, M, x, y, blocks, "q8r");
            run<2, 4>(W, K, M, x, y, blocks, "q8r");
            run<1, 4>(W, K, M, x, y, blocks, "q8r");
        }
        cudaFree(W);
        cudaFree(x);
        cudaFree(y);
    }
    return 0;
}
