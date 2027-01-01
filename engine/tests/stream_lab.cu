// stream_lab: how fast can the 56 blocks of a launch stream a matrix of 8-bit rows (6176 x 2176 bytes) into their registers, by the way it is asked for. No products but a sum that keeps the loads
// stream_lab: us for the matrix, GB/s
#include <cstdint>
#include <cstdio>
#include "warm.h"
#include <algorithm>
#include <vector>
#include "../src/q8l.cuh"
using namespace neo;
constexpr int NR = 6176, RB = 2176;
template <int M>
__device__ __forceinline__ uint32_t row(const uint8_t* p, int lane) {
    uint32_t s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t* const sb = p + (2 * k + (lane >> 4)) * 272;
        uint4 v;
        if (M == 1) asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(sb + 16 * (lane & 15)));
        else v = q8l_ld128(sb + 16 * (lane & 15));
        s += v.x ^ v.y ^ v.z ^ v.w;
        if (M == 0 || M == 1) s += q8l_ld16(sb + 256 + 2 * ((lane & 15) >> 1));
    }
    if (M == 3) {  // the scales of the row's eight pieces: 16 bytes a piece, by the lanes that have none of the others: one load of 128 bytes over the warp
        const uint4 v = q8l_ld128(p + (lane & 7) * 272 + 256);
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    return s;
}
// A: rows on their way a warp; O: 0 a block's rows lie together, 1 dealt out in turn
template <int M, int W, int A, int O>
__global__ void __launch_bounds__(W * 32, 1) k_stream(const uint8_t* __restrict__ q, uint32_t* out) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5, b = blockIdx.x, B = gridDim.x, r0 = b * NR / B, n = (b + 1) * NR / B - r0;
    uint32_t s = 0;
#pragma unroll 1
    for (int i = wi; i < n; i += A * W) {
        uint32_t t[A];
#pragma unroll
        for (int a = 0; a < A; ++a) {
            const int j = min(i + a * W, n - 1);
            t[a] = row<M>(q + (size_t)(O ? min(j * B + b, NR - 1) : r0 + j) * RB, lane);
        }
#pragma unroll
        for (int a = 0; a < A; ++a) s ^= t[a];
    }
    if (s == 0x12345678u) out[threadIdx.x] = s;
}
int main() {
    warm_up();
    uint8_t* q, *junk; uint32_t* o; const size_t bytes = (size_t)NR * RB;
    cudaMalloc(&q, bytes * 24), cudaMalloc(&o, 4096), cudaMemset(q, 1, bytes * 24); (void)junk;
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    auto go = [&](const char* name, auto f, int W) {
        std::vector<float> v;
        for (int r = 0; r < 96; ++r) { cudaEventRecord(a); f(q + bytes * (r % 24)); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (r >= 24) v.push_back(ms * 1000); }
        std::sort(v.begin(), v.end()); printf("%-64s %6.1f us  %5.0f GB/s\n", name, v[v.size() / 2], bytes / v[v.size() / 2] / 1000);
    };
#define G(M, W, A, O, name) go(name, [&](const uint8_t* p) { k_stream<M, W, A, O><<<56, W * 32>>>(p, o); }, W)
    for (int again = 0; again < 2; ++again) {
        G(0, 20, 1, 0, "as the mixer: 16 bytes + scale a lane, 1 row on its way"); G(0, 20, 2, 0, "  2 rows on their way"); G(0, 20, 2, 1, "  2, dealt out in turn"); G(0, 20, 4, 0, "  4 rows");
        G(1, 20, 2, 0, "  2, ld.cg"); G(2, 20, 2, 0, "  2, without the scales"); G(3, 20, 2, 0, "  2, scales as one load a row"); G(3, 20, 2, 1, "  2, scales as one load a row, in turn"); G(2, 20, 2, 1, "  2, without the scales, in turn");
        G(3, 16, 2, 0, "  16 warps, 2, scales as one load"); G(3, 20, 4, 1, "  4, scales as one load, in turn");
    }
}
