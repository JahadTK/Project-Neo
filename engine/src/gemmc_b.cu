// Project Neo: k_gemmC instantiations, Q8L and the IQ3_S experts (gemmc.cuh)
#include "gemmn.h"
#include "dequant.cuh"
#include "dot.cuh"
#include "util.h"
#include "gemmh.cuh"
#include "gemmn.cuh"
#include "gemml.cuh"
#include "gemmc.cuh"

#include <algorithm>

// the version with SUM16 is compiled only for what two linked cards use: kernel code takes memory of the card
template <int T> constexpr bool on_pair() { return T == neo::T_Q8L; }
#define GC_RUN(n) (on_pair<T>() && gemm_sum16() ? k_gemmC<T, n, on_pair<T>()> : k_gemmC<T, n, false>)<<<grid, 256, 0, st>>>(GC_ARGS)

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
            GC_RUN(4);
            return;
        }
    GC_RUN(0);
}
#define GC_INST(T)                                                                                                       \
    template void launchC<T>(const DW&, const __half*, const float*, const float*, const int*, float*, int, const int*,  \
                             const GTile*, const int*, int, int, cudaStream_t, int, float*, size_t)
GC_INST(T_Q8L);
GC_INST(T_I3L);
GC_INST(T_I3L8);
namespace {
// The last 4 rows of a Q8L matrix whose others fill the tiles of 128 (the mixers' first one: 256 + 4): k_gemmC would compute a whole tile for
// them. A block is a token and a part of K, a thread one stage of 32 values; then one thread a row adds the stages up. k_gemmC's arithmetic in
// k_gemmC's order: the same bits
__global__ void __launch_bounds__(64) k_gemm_few(const uint8_t* __restrict__ W, size_t rb, int K, int m0, int nr, const __half* __restrict__ Xh,
                                                 const float* __restrict__ sinv, float* __restrict__ out, int ldy, size_t pstride) {
    __shared__ float2 sm[256][4];  // [stage][row]: the products' sum, the scale
    const int t = blockIdx.x, tid = threadIdx.x, ks = gridDim.y;
    const int kb = (int)((long)K / 128 * blockIdx.y / ks) * 128, ke = (int)((long)K / 128 * (blockIdx.y + 1) / ks) * 128, n = (ke - kb) / 32;
    for (int s = tid; s < n; s += 64) {
        const int k = kb + 32 * s, j = (k >> 5) & 7;
        const uint8_t* const b = W + (size_t)m0 * rb + (size_t)(k >> 8) * 272;
        const uint4* const xp = (const uint4*)(Xh + (size_t)t * K + k);
        uint4 x[4], w[4][2];
        uint32_t d[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = __ldg(xp + i);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* const q = b + (size_t)(r < nr ? r : 0) * rb;
            w[r][0] = __ldg((const uint4*)(q + 32 * j)), w[r][1] = __ldg((const uint4*)(q + 32 * j + 16)), d[r] = __ldg((const uint16_t*)(q + 256) + j);
        }
        const uint32_t xv[16] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w, x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t u[16];
            gn_s8x8(w[r][0].x, w[r][0].y, u), gn_s8x8(w[r][0].z, w[r][0].w, u + 4), gn_s8x8(w[r][1].x, w[r][1].y, u + 8), gn_s8x8(w[r][1].z, w[r][1].w, u + 12);
            half2 a = __hmul2(*(const half2*)&u[0], *(const half2*)&xv[0]);
#pragma unroll
            for (int i = 1; i < 16; ++i) a = __hfma2(*(const half2*)&u[i], *(const half2*)&xv[i], a);
            sm[s][r] = make_float2(__low2float(a) + __high2float(a), gn_h(d[r]));
        }
    }
    __syncthreads();
    if (tid >= nr) return;
    int sb = 0x3f800000;
    float acc = 0.f;
    const float* const si = sinv + (size_t)t * (K / 256);
    for (int s = 0; s < n; ++s) {
        const int k = kb + 32 * s;
        if (!(k & 255) || !s) {
            const int nb = __float_as_int(__ldg(si + (k >> 8)));
            acc *= __int_as_float(sb - nb + 0x3f800000), sb = nb;
        }
        const float2 v = sm[s][tid];
        acc = fmaf(v.y, v.x, acc);
    }
    out[(size_t)blockIdx.y * pstride + (size_t)t * ldy + m0 + tid] = acc * __int_as_float(sb);
}
}  // namespace
void gemm_few_launch(const DW& W, int m0, int nr, const __half* xh, const float* xsinv, float* out, int ldy, size_t pstride, int T, int ks, cudaStream_t st) {
    k_gemm_few<<<dim3((unsigned)T, (unsigned)ks), 64, 0, st>>>(W.d, W.row_bytes, (int)W.K, m0, nr, xh, xsinv, out, ldy, pstride);
    CK(cudaGetLastError());
}
}  // namespace neo
