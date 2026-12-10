// Project Neo microbenchmark: the hc up-projection shape (Q8L, K = 256, M = 8192, one column) with 40 matrices in
// rotation (L2-cold, like decode) vs one matrix (L2-hot), for a few kernel variants.
// usage: bench_q8l
#include "../src/dequant.cuh"
#include "../src/q8l.cuh"
#include "../src/util.h"

#include <cstdio>
#include <vector>

using namespace solo;

constexpr int NE = 2048, NM = 40;
constexpr size_t RB = 272, MB = (size_t)4 * NE * RB;

// A: one warp = 2 columns (4 rows each), half-warp per row (as k_q8l_hc_up_mix without the prologue)
__global__ void __launch_bounds__(256) kA(const uint8_t* __restrict__ W, const float* __restrict__ lo, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, hf = lane >> 4;
    const int i0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    Q8Lw w[2][2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k) q8l_load256(W + (size_t)((hf + 2 * k) * NE + i0 + cc) * RB, lane, w[cc][k]);
    float xv[16];
    q8l_x(lo, 0, lane, true, xv);
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        float g0 = q8l_dot(w[cc][0], xv), g1 = q8l_dot(w[cc][1], xv);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            g0 += __shfl_xor_sync(0xffffffffu, g0, o);
            g1 += __shfl_xor_sync(0xffffffffu, g1, o);
        }
        if ((lane & 15) == 0) {
            out[hf * NE + i0 + cc] = g0;
            out[(hf + 2) * NE + i0 + cc] = g1;
        }
    }
}

// A0: kA's loads only (xor of the words), no products
__global__ void __launch_bounds__(256) kA0(const uint8_t* __restrict__ W, const float* __restrict__ lo, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, hf = lane >> 4;
    const int i0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    Q8Lw w[2][2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k) q8l_load256(W + (size_t)((hf + 2 * k) * NE + i0 + cc) * RB, lane, w[cc][k]);
    uint32_t a = 0;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
        for (int k = 0; k < 2; ++k) a ^= w[cc][k].q.x ^ w[cc][k].q.y ^ w[cc][k].q.z ^ w[cc][k].q.w ^ w[cc][k].d;
    if (a == 0x12345u) out[i0] = 1.f;
}

// B: pure streaming read of the same bytes (16-byte cg loads, xor-reduce), the bandwidth reference
__global__ void __launch_bounds__(256) kB(const uint8_t* __restrict__ W, size_t n16, float* __restrict__ out) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n16; i += (size_t)gridDim.x * 256) {
        const uint4 v = q8l_ld128(W + 16 * i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) out[0] = 1.f;
}

__global__ void kSpin(float* p, int n) {
    float v = threadIdx.x;
    for (int i = 0; i < n; ++i) v = fmaf(v, 1.0000001f, 0.5f);
    if (v == 1.2345f) p[0] = v;
}

__global__ void kEmpty(float* out) {
    if (threadIdx.x == 999) out[0] = 1.f;
}

template <class F>
static float timeit(F f, int it = 400) {
    for (int i = 0; i < 40; ++i) f(i);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < it; ++i) f(i);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    CK(cudaGetLastError());
    return ms * 1000 / it;
}

int main() {
    uint8_t* W;
    CK(cudaMalloc(&W, MB * NM));
    std::vector<uint8_t> h(MB * NM);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint8_t)(i * 2654435761u >> 13);
    for (size_t r = 0; r < (size_t)4 * NE * NM; ++r) {  // sane fp16 scales
        for (int k = 0; k < 8; ++k) {
            h[r * RB + 256 + 2 * k] = 0x00;
            h[r * RB + 257 + 2 * k] = 0x20;
        }
    }
    CK(cudaMemcpy(W, h.data(), h.size(), cudaMemcpyHostToDevice));
    float *lo, *out;
    CK(cudaMalloc(&lo, 256 * 4));
    CK(cudaMemset(lo, 0, 256 * 4));
    CK(cudaMalloc(&out, 4 * NE * 4));
    const double gb = MB / 1e3;
    {
        const double t0 = now_s();
        while (now_s() - t0 < 3.0) {
            kSpin<<<224, 256>>>(out, 200000);
            CK(cudaDeviceSynchronize());
        }
    }
    float te = timeit([&](int) { kEmpty<<<128, 256>>>(out); });
    printf("empty kernel 128x256: %.2f us\n", te);
    for (int rot : {1, NM}) {
        float ta = timeit([&](int i) { kA<<<NE / 16, 256>>>(W + (i % rot) * MB, lo, out); });
        printf("rot %2d  kA hc_up 2 col/warp: %6.2f us  %6.1f GB/s\n", rot, ta, gb / ta);
        float t0 = timeit([&](int i) { kA0<<<NE / 16, 256>>>(W + (i % rot) * MB, lo, out); });
        printf("rot %2d  kA0 loads only:      %6.2f us  %6.1f GB/s\n", rot, t0, gb / t0);
        for (int bl : {112}) {
            float tb = timeit([&](int i) { kB<<<bl, 256>>>(W + (i % rot) * MB, MB / 16, out); });
            printf("rot %2d  kB stream %3d blocks: %6.2f us  %6.1f GB/s\n", rot, bl, tb, gb / tb);
        }
    }
    return 0;
}
