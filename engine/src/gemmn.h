// Project Neo: the k-paired half2 prompt GEMM (gemmn.cuh), compiled in gemmn_a.cu / gemmn_b.cu / gemmn_c.cu
#pragma once
#include <cuda_fp16.h>
#include "gemm.h"

namespace solo {
template <int T>
void launchN(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
             const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, int bt, cudaStream_t st,
             int ks, float* part, size_t pstride);
void gemmn_set_dbg(int v);
}  // namespace solo
