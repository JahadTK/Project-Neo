// Project Neo: k_gemmN instantiations, group c (gemmn.cuh)
#include "gemmn.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "gemmh.cuh"
#include "gemmn.cuh"

namespace solo {
template <int T>
void launchN(const DW& W, const __half* xh, const float* xsinv, const float* xs16, const int* xrow, float* Y, int ldy,
             const int* yrow, const GTile* tiles, const int* ntiles, int max_tiles, int mode, int bt, cudaStream_t st,
             int ks, float* part, size_t pstride) {
    gn_launch<T>(W, xh, xsinv, xs16, xrow, Y, ldy, yrow, tiles, ntiles, max_tiles, mode, bt, st, ks, part, pstride);
}
template void launchN<T_Q8_0>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_Q4_K>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_Q5_K>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_Q6_K>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_IQ4_XS>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_IQ1_M>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);

void gemmn_set_dbg_c(int v) { CK(cudaMemcpyToSymbol(g_gn_dbg, &v, sizeof v)); }
}  // namespace solo
