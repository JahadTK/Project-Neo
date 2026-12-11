// Project Neo: a prefix sum over one block of 1,024 threads
#pragma once
#include <cuda_runtime.h>

namespace solo {
namespace {
// exclusive scan of one int per thread over the block (1024 threads); returns the total in *tot
__device__ int bscan(int v, int* tot) {
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int z = ws[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        ws[lane] = z;
    }
    __syncthreads();
    const int before = (w ? ws[w - 1] : 0) + x - v;
    *tot = ws[31];
    __syncthreads();
    return before;
}

}  // namespace
}  // namespace solo
