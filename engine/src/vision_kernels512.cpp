// Project Neo: the vision encoder's kernels at AVX-512 (vision_simd.inc), compiled with -mavx512f -mfma and called only
// when the CPU reports AVX-512F at run time. The release library still runs on any 64-bit machine.
#include "vision_kernels.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstddef>

namespace solo {
namespace vision {

namespace tiled512 {
// 16 lanes; a 4 x 6 register tile is 24 accumulators, 6 vectors of X and 1 of W: 31 of the 32 registers.
struct V {
    using T = __m512;
    static constexpr int W = 16, R = 4, C = 6;
    static constexpr int KV = 4, AQ = 6;  // attention scores: 6 queries x 4 vectors of keys, 24 accumulators
    static T zero() { return _mm512_setzero_ps(); }
    static T load(const float* p) { return _mm512_loadu_ps(p); }
    static T loadn(const float* p, int n) { return n >= 16 ? load(p) : _mm512_maskz_loadu_ps((__mmask16)((1u << n) - 1), p); }
    static void storen(float* p, T v, int n) {
        if (n >= 16) _mm512_storeu_ps(p, v);
        else _mm512_mask_storeu_ps(p, (__mmask16)((1u << n) - 1), v);
    }
    static T fma(T a, T b, T c) { return _mm512_fmadd_ps(a, b, c); }
    static T set1(float x) { return _mm512_set1_ps(x); }
    static float hsum(T v) { return _mm512_reduce_add_ps(v); }
};
#include "vision_simd.inc"
}  // namespace tiled512

void gemm_avx512(const float* W, const float* X, float* Y, int M, int K, int T, int ldy) { tiled512::gemm(W, X, Y, M, K, T, ldy); }
void attention_avx512(const float* q, const float* k, const float* v, float* out, int N, int HD, int nq) { tiled512::attention(q, k, v, out, N, HD, nq); }

}  // namespace vision
}  // namespace solo
