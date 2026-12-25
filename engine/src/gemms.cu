// Project Neo: k_gemmS instantiations (gemms.cuh)
#include "gemmn.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "gemmh.cuh"
#include "gemmn.cuh"
#include "gemms.cuh"

namespace neo {
bool gemm_small_ok(const DW& W) {
    const int t = W.type;
    if (t >= 200) return W.K == 256 && W.M % 256 == 0;  // two cards' halves (half.cuh)
    return (W.K == 2048 || W.K == 512) && W.M % 256 == 0 &&
           (t == T_I3L || t == T_I3L8 || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS ||
            t == T_2XXL || t == T_2XSL || t == T_2SL || t == T_3XXL);
}
void gemm_small_launch(const DW& W, const __half* xh, const float* xsinv, const int* xrow, float* Y, int ldy,
                       const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, cudaStream_t st) {
#define GS_CASE(T) case T: launchS<T>(W, xh, xsinv, xrow, Y, ldy, yrow, tiles, ntiles, max_tiles, st); break
    switch (W.type) {
        GS_CASE(T_I3L);
        GS_CASE(T_I3L8);
        GS_CASE(T_IQ2_XXS);
        GS_CASE(T_IQ2_XS);
        GS_CASE(T_IQ2_S);
        GS_CASE(T_IQ3_XXS);
        GS_CASE(T_2XXL);
        GS_CASE(T_2XSL);
        GS_CASE(T_2SL);
        GS_CASE(T_3XXL);
        GS_CASE(T_I3L8 + T_HALF);
        GS_CASE(T_2XXL + T_HALF);
        GS_CASE(T_2XSL + T_HALF);
        GS_CASE(T_2SL + T_HALF);
        GS_CASE(T_3XXL + T_HALF);
        default: throw std::runtime_error("k_gemmS: unsupported type");
    }
#undef GS_CASE
}
}  // namespace neo
