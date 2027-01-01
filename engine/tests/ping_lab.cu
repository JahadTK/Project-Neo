// ping_lab: how long rows take from one card to the other: both cards run one launch of 56 blocks; a block writes its share of T rows of 2,048 values into the other card's memory and
// waits for the same share from there, 200 times. us one way, by how the shares are cut
#include <cstdint>
#include <cstdio>
#include "warm.h"
#include <algorithm>
#include <thread>
#include <cuda_runtime.h>
constexpr int B = 56, N = 2048, R = 200;
// 3, 4: 0 and 1 with the lanes on the lines: a store of a warp stays in one line of 128 bytes; 5: groups of 8, a block's words of all rows packed together, from a line's start on (the
// receiver finds them there; here it only waits for all words)
// CUT 0: equal shares (36 or 37 rows); 1: whole groups of 8 rows (32 or 40); 2: whole groups of 32 (128 bytes; 64 shares, 8 blocks have two)
__device__ __forceinline__ void share(int cut, int b, int& r0, int& n) {
    if (cut == 0 || cut == 3) r0 = b * N / B, n = (b + 1) * N / B - r0;
    else if (cut == 1 || cut >= 4) r0 = b * (N / 8) / B * 8, n = (b + 1) * (N / 8) / B * 8 - r0;
    else r0 = b < 8 ? b * 64 : 512 + (b - 8) * 32, n = b < 8 ? 64 : 32;
}
__global__ void __launch_bounds__(640, 1) k_ping(volatile uint32_t* in, volatile uint32_t* out, int cut, int T, int first, int all, unsigned long long* tm) {
    const int b = blockIdx.x, tid = threadIdx.x;
    int r0, n;
    share(cut, b, r0, n);
    if (tid == 0 && b == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); tm[0] = t; }
    // all: a block waits for a whole eighth of the rows (256 values), as the mixer does
    const int w0 = all ? b % 8 * 256 : r0, wn = all ? 256 : n;
    auto send = [&](uint32_t v, int r) {
        volatile uint32_t* const o = out + (size_t)(r & 1) * 8 * N;
        if (cut < 3) for (int i = tid; i < T * n; i += 640) o[i / n * N + r0 + i % n] = v;
        else if (cut < 5) {
            for (int i = tid; i < T * 96; i += 640) {  // 96: three lines from the one in which the share begins
                const int c = i / 96, w = (r0 & ~31) + i % 96;
                if (w >= r0 && w < r0 + n) o[c * N + w] = v;
            }
        } else for (int i = tid; i < T * n; i += 640) o[b * ((T * 40 + 31) & ~31) + i] = v;
    };
    const int stride = (T * 40 + 31) & ~31;
#pragma unroll 1
    for (int r = 1; r <= R; ++r) {
        const uint32_t v = r;
        if (first) send(v, r);
#pragma unroll 1
        for (int i = tid; i < T * wn; i += 640) {
            volatile uint32_t* p = in + (size_t)(r & 1) * 8 * N + i / wn * N + w0 + i % wn;
            if (cut == 5) {  // group g of row c: block h, its place there
                const int g = (w0 + i % wn) >> 3, h = (g * B + B - 1) / (N / 8) - ((g * B + B - 1) / (N / 8) * (N / 8) / B > g), q0 = h * (N / 8) / B, nq = (h + 1) * (N / 8) / B - q0;
                p = in + (size_t)(r & 1) * 8 * N + h * stride + i / wn * nq * 8 + (g - q0) * 8 + (i & 7);
            }
            unsigned k = 0;
            while (*p != v && ++k < 50000000u) {}
        }
        __syncthreads();
        if (!first) send(v, r);
        __syncthreads();
    }
    if (tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); tm[1 + b] = t; }
}
int main() {
    for (int d = 0; d < 2; ++d) cudaSetDevice(d), warm_up();
    uint32_t* box[2]; unsigned long long* tm[2]; cudaStream_t st[2];
    for (int d = 0; d < 2; ++d) cudaSetDevice(d), cudaMalloc(&box[d], 2 * 8 * N * 4 + 262144), cudaMalloc(&tm[d], 4096), cudaStreamCreate(&st[d]);
    cudaSetDevice(0), cudaDeviceEnablePeerAccess(1, 0), cudaSetDevice(1), cudaDeviceEnablePeerAccess(0, 0);
    for (int all : {1}) for (int T : {1, 2, 3, 4, 6}) for (int cut : {0, 3, 1, 4, 5, 2}) {
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            for (int d = 0; d < 2; ++d) cudaSetDevice(d), cudaMemset(box[d], 0, 2 * 8 * N * 4), cudaDeviceSynchronize();
            for (int d = 0; d < 2; ++d) cudaSetDevice(d), k_ping<<<B, 640, 0, st[d]>>>(box[d], box[1 - d], cut, T, d == 0, all, tm[d]);
            for (int d = 1; d >= 0; --d) cudaSetDevice(d), cudaDeviceSynchronize();
            unsigned long long t[57]; cudaMemcpy(t, tm[0], sizeof(t), cudaMemcpyDeviceToHost); unsigned long long e = 0; for (int b = 0; b < B; ++b) e = std::max(e, t[1 + b]);
            best = std::min(best, (e - t[0]) * 1e-3 / R / 2);
        }
        printf("%s, %d rows, %s: %.2f us one way\n", all ? "a block waits for 256 values a row" : "a block waits for its own share  ", T, cut == 0 ? "equal shares          " : cut == 1 ? "groups of 8           " : cut == 2 ? "groups of 32          " : cut == 3 ? "equal, lanes on lines " : cut == 4 ? "of 8, lanes on lines  " : "of 8, packed           ", best);
    }
    cudaError_t e = cudaGetLastError(); if (e) printf("error %s\n", cudaGetErrorString(e));
}
