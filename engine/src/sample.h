// Project Neo: GPU sampling of logits rows.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace solo {

struct SampleParams {
    float temp = 0.f;   // <= 0: greedy
    int top_k = 0;      // 0: off
    float top_p = 1.f;  // 1: off
    float min_p = 0.f;  // 0: off
};

// out_tok[r]: the sampled token of row r; out_p[r] (optional): the top probability of row r at temperature 1
void sample_rows(const float* logits, int rows, int V, const SampleParams& sp, uint64_t seed, int* out_tok,
                 float* out_p, cudaStream_t st);

// Loop guard nudge: subtract val[r] from the logit of token tok[r] in row r (tok[r] < 0: row untouched). Runs only
// when the guard has a penalty to apply, so the plain path launches nothing extra.
struct RowPen {
    int tok[32];
    float val[32];
};
void penalize_rows(float* logits, int rows, int V, const RowPen& p, cudaStream_t st);

}  // namespace solo
