// Project Neo: the vision encoder's hot kernels, compiled for AVX2.
//
// This translation unit is built with -mavx2 -mfma (engine/CMakeLists.txt). The rest of the library stays generic x86-64 so
// the release file runs on any 64-bit machine, and vision.cpp calls these only when the CPU reports AVX2 at run time
// (__builtin_cpu_supports). A machine without AVX2 uses the scalar path in vision.cpp instead.
#include "vision_kernels.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace solo {
namespace vision {

float dot_avx2(const float* r, const float* x, int K) {
    int k = 0;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; k + 16 <= K; k += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r + k), _mm256_loadu_ps(x + k), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r + k + 8), _mm256_loadu_ps(x + k + 8), a1);
    }
    for (; k + 8 <= K; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r + k), _mm256_loadu_ps(x + k), a0);
    __m256 acc = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; k < K; ++k) s += r[k] * x[k];
    return s;
}

// Y[t][m] = sum_k W[m][k] X[t][k], Y row stride ldy. One pass per weight row, all T tokens at once, so the row is read
// once and used T times: the loop is bound by the weight stream, not by the arithmetic.
//
// Blocked over tokens: a block of X (TB rows of K floats) stays in L2 while the weight rows stream past. Without it, a wide
// K (the 4304-wide FFN down projection) evicts X between rows and the rate halves.
void matmul_avx2(const float* W, const float* X, float* Y, int M, int K, int T, int ldy) {
    constexpr int TB = 8;  // tokens per block: 8*K floats of X, 32 KB at K = 1024, 137 KB at K = 4304
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tn = std::min(TB, T - t0);
        const float* xb = X + (size_t)t0 * K;
        for (int m = 0; m < M; ++m) {
            const float* r = W + (size_t)m * K;
            for (int t = 0; t < tn; ++t) Y[(size_t)(t0 + t) * ldy + m] = dot_avx2(r, xb + (size_t)t * K, K);
        }
    }
}

void axpy_avx2(float* o, const float* v, float w, int n) {
    const __m256 wv = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(wv, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o + i)));
    for (; i < n; ++i) o[i] += w * v[i];
}

namespace tiled {
// AVX2: 8 lanes; a 4 x 3 register tile is 12 accumulators, 3 vectors of X and 1 of W: all 16 registers.
struct V {
    using T = __m256;
    static constexpr int W = 8, R = 4, C = 3;
    static constexpr int KV = 4, AQ = 3;  // attention scores: 3 queries x 4 vectors of keys, 12 accumulators
    static T zero() { return _mm256_setzero_ps(); }
    static T load(const float* p) { return _mm256_loadu_ps(p); }
    static __m256i mask(int n) {
        alignas(32) static const int m[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
        return _mm256_loadu_si256((const __m256i*)(m + 8 - n));
    }
    static T loadn(const float* p, int n) { return n >= 8 ? load(p) : _mm256_maskload_ps(p, mask(n)); }
    static void storen(float* p, T v, int n) {
        if (n >= 8) _mm256_storeu_ps(p, v);
        else _mm256_maskstore_ps(p, mask(n), v);
    }
    static T fma(T a, T b, T c) { return _mm256_fmadd_ps(a, b, c); }
    static T set1(float x) { return _mm256_set1_ps(x); }
    static float hsum(T v) {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        return _mm_cvtss_f32(lo);
    }
};
#include "vision_simd.inc"
}  // namespace tiled

void gemm_avx2(const float* W, const float* X, float* Y, int M, int K, int T, int ldy) { tiled::gemm(W, X, Y, M, K, T, ldy); }
void attention_avx2(const float* q, const float* k, const float* v, float* out, int N, int HD, int nq) { tiled::attention(q, k, v, out, N, HD, nq); }

}  // namespace vision
}  // namespace solo
