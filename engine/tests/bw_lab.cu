// bw_lab: how fast a card's memory can be read, by the order in which the blocks take it. MB of data once through, nothing computed but an exclusive or
#include <cstdio>
#include <algorithm>
#include <cuda_runtime.h>
#include "warm.h"
// P 0: a block has a contiguous 56th; 1: pieces of CH bytes dealt round the warps of all blocks (block first); 2: the same, warp first; a warp's load: 32 lanes x 16 bytes = 512 bytes
template <int P, int AH>
__global__ void __launch_bounds__(1024, 1) k_read(const uint4* __restrict__ m, size_t bytes, int ch, unsigned* o) {
    const int nw = blockDim.x / 32, w = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = gridDim.x, b = blockIdx.x;
    const size_t n = bytes / ch;  // pieces
    const int per = ch / 512;     // loads a piece
    size_t p, step, end;
    if (P == 0) p = n * b / nb + w, step = nw, end = n * (b + 1) / nb;
    else if (P == 1) p = b + (size_t)nb * w, step = (size_t)nb * nw, end = n;
    else p = w + (size_t)nw * b, step = (size_t)nb * nw, end = n;
    unsigned x = 0;
    uint4 v[AH];
    int k = 0;
    size_t q = p;
    auto at = [&]() -> const uint4* { return m + (q * ch + (size_t)k * 512) / 16 + lane; };
    auto next = [&] { if (++k == per) k = 0, q += step; };
#pragma unroll
    for (int i = 0; i < AH; ++i) { v[i] = q < end ? __ldcg(at()) : make_uint4(0, 0, 0, 0); next(); }
    const size_t total = p < end ? ((end - 1 - p) / step + 1) * per : 0;
    for (size_t i = 0; i < total; i += AH)
#pragma unroll
        for (int j = 0; j < AH; ++j) {
            x ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
            if (q < end) v[j] = __ldcg(at());
            next();
        }
    if (x == 12345) *o = x;
}
int main() {
    warm_up(2.5);
    const size_t MAX = (size_t)1 << 30; uint4* m; unsigned* o; cudaMalloc(&m, MAX); cudaMemset(m, 1, MAX); cudaMalloc(&o, 4);
    cudaEvent_t a, b; cudaEventCreate(&a), cudaEventCreate(&b);
    auto t = [&](auto f, size_t bytes) { float best = 1e9f; for (int r = 0; r < 12; ++r) { cudaEventRecord(a); for (int i = 0; i < 8; ++i) f(m + (i * bytes) % (MAX - bytes) / 16); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms / 8); } return bytes / best * 1e-6; };
    for (size_t mb : {13, 120}) {
        const size_t by = mb << 20;
        for (int w : {16, 24, 32}) for (int ch : {512, 2048, 4096}) {
            printf("%4zu MB, %2d warps, pieces of %4d:", mb, w, ch);
            printf("  own 56th %4.0f", t([&](const uint4* p) { k_read<0, 4><<<56, w * 32>>>(p, by, ch, o); }, by));
            printf("  round blocks %4.0f", t([&](const uint4* p) { k_read<1, 4><<<56, w * 32>>>(p, by, ch, o); }, by));
            printf("  round warps %4.0f", t([&](const uint4* p) { k_read<2, 4><<<56, w * 32>>>(p, by, ch, o); }, by));
            printf("  | 8 on their way: %4.0f %4.0f %4.0f GB/s\n", t([&](const uint4* p) { k_read<0, 8><<<56, w * 32>>>(p, by, ch, o); }, by), t([&](const uint4* p) { k_read<1, 8><<<56, w * 32>>>(p, by, ch, o); }, by), t([&](const uint4* p) { k_read<2, 8><<<56, w * 32>>>(p, by, ch, o); }, by));
        }
    }
    if (cudaGetLastError() != cudaSuccess) printf("error\n");
}
