// Project Neo: k_gemmN instantiations, group d (D2L types) (gemmn.cuh)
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
template void launchN<T_2XXL>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_2XSL>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_2SL>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
template void launchN<T_3XXL>(const DW&, const __half*, const float*, const float*, const int*, float*, int,
                           const int*, const GTile*, const int*, int, int, int, cudaStream_t, int, float*, size_t);
}  // namespace solo
