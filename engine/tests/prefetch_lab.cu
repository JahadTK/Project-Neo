// prefetch_lab: does the card's prefetch into the L2 do anything? A launch asks for N bytes with it, waits a while, then streams them into registers; the time of the streaming, by the timer
#include <cstdint>
#include <cstdio>
#include "warm.h"
#include <algorithm>
#include <vector>
#include "../src/q8l.cuh"
using namespace neo;
__device__ unsigned long long tm_[4][56];
__device__ __forceinline__ unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// M: 0 nothing, 1 prefetch.global.L2, 3 plain loads (what a perfect prefetch would give), 4 ld.cg with nobody waiting for the registers
template <int M>
__global__ void __launch_bounds__(640, 1) k_pf(const uint8_t* __restrict__ q, int bytes, int step, int wait, int pace, int warps, uint32_t* out) {
    const int tid = threadIdx.x, B = gridDim.x, b = blockIdx.x;
    uint32_t s = 0;
    const int c0 = clock();
    if (tid == 0) tm_[0][b] = now();
    if (M)
#pragma unroll 1
        for (size_t i = (size_t)(b * warps * 32 + tid) * step, n = 0; i < (size_t)bytes && tid < warps * 32; i += (size_t)B * warps * 32 * step, ++n) {  // warps: how many a block do it, pace: clocks between two of a warp
            while ((int)clock() - c0 < (int)n * pace) {}
            if (M == 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(q + i));
            if (M == 3) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(q + i)); s += v; }
        }
    if (tid == 0) tm_[1][b] = now();
    while ((int)clock() - c0 < wait) {}
    __syncthreads();
    if (tid == 0) tm_[2][b] = now();
#pragma unroll 1
    for (size_t i = (size_t)(b * 640 + tid) * 16; i < (size_t)bytes; i += (size_t)B * 640 * 16) {
        const uint4 v = q8l_ld128(q + i);
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (s == 0x12345678u) out[tid] = s;
    __syncthreads();
    if (tid == 0) tm_[3][b] = now();
}
int main() {
    warm_up();
    uint8_t* q; uint32_t* o; const size_t big = 512u << 20;
    cudaMalloc(&q, big), cudaMalloc(&o, 4096), cudaMemset(q, 1, big);
    auto go = [&](const char* name, auto f, int bytes) {
        std::vector<double> a, w;
        for (int r = 0; r < 40; ++r) {
            f(q + (size_t)(r % 40) * (12u << 20)); cudaDeviceSynchronize();
            unsigned long long t[4][56]; cudaMemcpyFromSymbol(t, tm_, sizeof(t));
            unsigned long long z = ~0ull, p = 0, s0 = ~0ull, e = 0; for (int b = 0; b < 56; ++b) z = std::min(z, t[0][b]), p = std::max(p, t[1][b]), s0 = std::min(s0, t[2][b]), e = std::max(e, t[3][b]);
            if (r >= 8) a.push_back((e - s0) * 1e-3), w.push_back((p - z) * 1e-3);
        }
        std::sort(a.begin(), a.end()), std::sort(w.begin(), w.end()); printf("%-46s %5.2f MB: asked for in %5.1f us, streamed in %5.1f us, %5.0f GB/s\n", name, bytes / 1e6, w[16], a[16], bytes / a[16] / 1000);
    };
#define G(M, st, pc, wp, name) go(name, [&](const uint8_t* p) { k_pf<M><<<56, 640>>>(p, by, st, 60000, pc, wp, o); }, by)
    for (int by : {2 << 20, 3 << 20, 7 << 19}) {
        G(0, 32, 0, 20, "nothing before");
        for (int wp : {20, 8, 2}) for (int pc : {0, 100, 200, 400, 800}) { char t[96]; snprintf(t, sizeof t, "prefetch each 32, %d warps, %d clocks", wp, pc); G(1, 32, pc, wp, t); }
        for (int pc : {0, 400, 1600}) { char t[96]; snprintf(t, sizeof t, "prefetch each 128, 8 warps, %d clocks", pc); G(1, 128, pc, 8, t); }
        G(3, 32, 0, 20, "a load each 32 bytes");
    }
    cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e));
}
