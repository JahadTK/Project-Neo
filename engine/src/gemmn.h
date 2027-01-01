// Project Neo: the k-paired half2 prompt GEMM (gemmn.cuh), compiled in gemmn_a.cu / gemmn_b.cu / gemmn_c.cu
#pragma once
#include <cuda_fp16.h>
#include "gemm.h"

namespace neo {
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
bool gemm_sum16();  // k_gemmC adds the halves of a partial sum in one instruction (gc_add): on two linked cards, NEO_FP16_READ_PAIR=0: never
// k_gemm_few (gemmc_b.cu): rows m0 .. m0 + nr - 1 (at most 4) of a Q8L matrix, K in ks parts pstride apart in out
void gemm_few_launch(const DW& W, int m0, int nr, const __half* xh, const float* xsinv, float* out, int ldy, size_t pstride, int T, int ks,
                     cudaStream_t st);
// k_gemmS (gemms.cuh, compiled in gemms.cu): expert tiles of at most 8 tokens
void gemm_small_launch(const DW& W, const __half* xh, const float* xsinv, const int* xrow, float* Y, int ldy,
                       const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, cudaStream_t st);
}  // namespace neo
