// Project Neo: the vision encoder's AVX2 kernels (vision_kernels.cpp). Called only when the CPU has AVX2.
#pragma once

namespace solo {
namespace vision {

float dot_avx2(const float* r, const float* x, int K);
void matmul_avx2(const float* W, const float* X, float* Y, int M, int K, int T, int ldy);
// o += sum_s w[s] * v[s][:n]: the attention output pass, one row of v per weight
void axpy_avx2(float* o, const float* v, float w, int n);

// Full attention for one head (vision_simd.inc), tiled so a block of K stays in cache while many queries use it.
// q, out: [nq][HD], a range of this head's queries; k, v: [N][HD], all of its keys and values.
void attention_avx2(const float* q, const float* k, const float* v, float* out, int N, int HD, int nq);  // nq queries, N keys
// Y[t][m] = sum_k W[m][k] X[t][k] with register tiles (vision_simd.inc): the matmul of the encoder
void gemm_avx2(const float* W, const float* X, float* Y, int M, int K, int T, int ldy);

// The same two at AVX-512 (vision_kernels512.cpp, built with -mavx512f), used only when the CPU has it. They differ from
// the AVX2 ones in fp32 rounding only (16-lane partial sums instead of 8).
void gemm_avx512(const float* W, const float* X, float* Y, int M, int K, int T, int ldy);
void attention_avx512(const float* q, const float* k, const float* v, float* out, int N, int HD, int nq);

}  // namespace vision
}  // namespace solo
