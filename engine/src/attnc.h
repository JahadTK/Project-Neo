// Project Neo: k_qsa_attend_c (attnc.cu), called by qsa_attend (ops.cu)
#pragma once
#include "kvs.h"

namespace solo {
// part of the tokens [t1, t2): per (token, head, chunk) the running max, the sum of weights and the 256 weighted sums
void qsa_attend_c(const float* q, const KVView& kv, float* part, const int* dpos, int T, int n_head, int n_kv, int nch, float scale,
                  const int* cells, const int* ncell, int lmax, int t1, int t2, cudaStream_t st);
}  // namespace solo
