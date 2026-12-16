// Project Neo: the k-paired half2 prompt GEMM (gemmn.cuh), compiled in gemmn_a.cu / gemmn_b.cu / gemmn_c.cu
#pragma once
#include <cuda_fp16.h>
#include "gemm.h"

namespace solo {
template <int T>
void launchN(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
             const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, int bt, cudaStream_t st,
             int ks, float* part, size_t pstride);
// k_gemmC (gemmc.cuh, compiled in gemmc_*.cu): dense tiles of 128 tokens, expert tiles of 64
template <int T>
void launchC(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
             const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, cudaStream_t st, int ks,
             float* part, size_t pstride);
void gemmn_set_dbg(int v);
// k_gemmS (gemms.cuh, compiled in gemms.cu): expert tiles of at most 8 tokens
void gemm_small_launch(const DW& W, const __half* xh, const float* xsinv, const int* xrow, float* Y, int ldy,
                       const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, cudaStream_t st);
}  // namespace solo
