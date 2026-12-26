// Project Neo: k_gemmC instantiations, D2L and IQ1_M experts (gemmc.cuh)
#include "gemmn.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "gemmh.cuh"
#include "gemmn.cuh"
#include "gemml.cuh"
#include "gemmc.cuh"

#include <algorithm>

namespace neo {
template <int T>
void launchC(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
             const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, cudaStream_t st, int ks,
             float* part, size_t pstride) {
    static const int group = env_int("NEO_GEMM_GROUP", 4);  // token tiles that go through all rows of a dense matrix together; 1: all of them
    const int sw = xrow == nullptr && yrow == nullptr ? std::max(1, group) : 0;
    constexpr int BM = gc_dense<T>() ? 128 : 256;
    const unsigned rt = (unsigned)((W.M + BM - 1) / BM);
    const dim3 grid(sw ? (unsigned)max_tiles : rt, sw ? rt : (unsigned)max_tiles, (unsigned)ks);
#define GC_ARGS W.d, W.row_bytes, W.expert_bytes(), (int)W.K, (int)W.M, xh, xsinv, xs16, xrow, Y, ldy, yrow, tiles, ntiles, \
                mode, part, pstride, sw
    if constexpr (T == T_I3L8 || T == T_3XXL || T == T_2SL)
        if (W.K >= 2048 && ks == 1 && W.M % BM == 0) {  // ge_load reads groups of 4 rows: only whole row tiles
            k_gemmC<T, 4><<<grid, 256, 0, st>>>(GC_ARGS);
            return;
        }
    k_gemmC<T, 0><<<grid, 256, 0, st>>>(GC_ARGS);
}
#define GC_INST(T)                                                                                                       \
    template void launchC<T>(const DW&, const __half*, const float*, const float*, const int*, float*, int, const int*,  \
                             const GTile*, const int*, int, int, cudaStream_t, int, float*, size_t)
GC_INST(T_Q4_K);
GC_INST(T_Q5_K);
GC_INST(T_Q6_K);
// the IQ2 / IQ3 halves (half.cuh)
GC_INST(T_I3L8 + T_HALF);
GC_INST(T_2XXL + T_HALF);
GC_INST(T_2XSL + T_HALF);
GC_INST(T_2SL + T_HALF);
GC_INST(T_3XXL + T_HALF);
}  // namespace neo
