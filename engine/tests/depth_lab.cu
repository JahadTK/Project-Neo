// depth_lab: how many bytes a second the card reads when every warp keeps D units of 1 KB on their way (a ring: ask for k + D, use k), and what a small urgent load
// costs beside that. WORK: arithmetic a unit, in single-precision products a lane (as a weight kernel would do between two loads). usage: depth_lab
#include "../src/util.h"
#include <cstdio>
#include <vector>
using namespace neo;
__device__ __forceinline__ uint4 ld(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
constexpr int NW = 20;
template <int D, int WORK, bool URGENT>
__global__ void __launch_bounds__(NW * 32, 1) k_depth(const uint4* __restrict__ W, int units, const uint4* __restrict__ far_, int nfar, unsigned* out, unsigned* lat) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    if (URGENT && wi == NW - 1) {  // one warp of block 0 .. 55 loads a word now and then and measures how long it takes
        unsigned sum = 0, a = 0;
#pragma unroll 1
        for (int i = 0; i < 24; ++i) {
            const unsigned c0 = (unsigned)clock();
            const uint4 v = ld(far_ + ((size_t)(blockIdx.x * 24 + i) * 7919 * 16 + lane) % nfar);
            a ^= v.x;
            if (a == 0x12345678u) out[1] = a;  // the value has to be there
            const unsigned c1 = (unsigned)clock();
            if (i >= 4) sum += c1 - c0;
            while ((unsigned)clock() - c1 < 1500u) {}
        }
        if (lane == 0) lat[blockIdx.x] = sum / 20;
        return;
    }
    const int nw = URGENT ? NW - 1 : NW, step = gridDim.x * nw;
    int u = blockIdx.x * nw + wi;
    uint4 q[D][2];
    auto ask = [&](int k, int s) {
        if (k >= units) return;  // nothing is asked for beyond the end
        const uint4* p = W + (size_t)k * 64 + lane;
        q[s][0] = ld(p), q[s][1] = ld(p + 32);
    };
#pragma unroll
    for (int s = 0; s < D; ++s) ask(u + s * step, s);
    unsigned a = 0;
#pragma unroll
    for (int s = 0; s < D; ++s)
        if (u + s * step >= units) q[s][0] = q[s][1] = make_uint4(0, 0, 0, 0);
    float f = lane, g = 1.f;
#pragma unroll 1
    for (; u < units; u += D * step) {
#pragma unroll
        for (int s = 0; s < D; ++s) {
            if (u + s * step >= units) break;
            const uint4 x = q[s][0], y = q[s][1];
            ask(u + (D + s) * step, s);
            a ^= x.x ^ x.y ^ x.z ^ x.w ^ y.x ^ y.y ^ y.z ^ y.w;
            const float h = __uint_as_float(a & 0x3fffffffu);
#pragma unroll
            for (int k = 0; k < WORK / 2; ++k) f = fmaf(f, h, 1.f), g = fmaf(g, h, .5f);
        }
    }
    if (a == 0x9e3779b9u || f + g == 1234.5f) out[0] = a;
}
int main() {
    const size_t MB = 1 << 20, TOTAL = 2048 * MB, ONE = 16 * MB;
    uint4 *W; unsigned *out, *lat;
    CK(cudaMalloc(&W, TOTAL)); CK(cudaMemset(W, 0x5a, TOTAL)); CK(cudaMalloc(&out, 64)); CK(cudaMalloc(&lat, 56 * 4));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto run = [&](int D, int work, auto k, auto ku) {
        const int n = 96, it = 960;
        for (int i = 0; i < 300; ++i) k(W + (size_t)(i % n) * ONE / 16);
        CK(cudaEventRecord(a)); for (int i = 0; i < it; ++i) k(W + (size_t)(i % n) * ONE / 16); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        double s = 0;
        for (int i = 0; i < 20; ++i) { ku(W + (size_t)(i % n) * ONE / 16); unsigned h[56]; CK(cudaMemcpy(h, lat, sizeof(h), cudaMemcpyDeviceToHost)); for (unsigned v : h) s += v; }
        printf("%2d KB a warp on their way (%2d KB an SM), %3d products a unit: 16.8 MB in %5.1f us = %3.0f GB/s | a small load beside it %5.2f us\n", D, D * NW, work, ms * 1e3 / it, ONE / (ms * 1e3 / it) / 1e3, s / 20 / 56 / 1328);
        fflush(stdout);
    };
    const int units = (int)(ONE / 1024);
    const uint4* F = W + 1600 * MB / 16; const int NF = (int)(400 * MB / 16);
#define T(D, WK) run(D, WK, [&](const uint4* w) { k_depth<D, WK, false><<<56, NW * 32>>>(w, units, F, NF, out, lat); }, [&](const uint4* w) { k_depth<D, WK, true><<<56, NW * 32>>>(w, units * 6, F, NF, out, lat); });
    T(1, 0) T(2, 0) T(3, 0) T(4, 0) T(1, 64) T(2, 64) T(3, 64) T(4, 64) T(1, 160) T(2, 160) T(3, 160) T(1, 300) T(2, 300) T(3, 300)
    CK(cudaGetLastError());
}
