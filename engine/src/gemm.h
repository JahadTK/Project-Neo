// Project Neo: weight GEMMs for prompt reading (many tokens per weight read).
#pragma once
#include "matvec.h"

namespace solo {

// A tile of up to 64 tokens that share one expert: logical tokens [start, start+cnt) of a pair list.
struct GTile {
    int e, start, cnt;
};

// Y[yrow(i)][m] (+)= sum_k W_e[m][k] X[xrow(i)][k] for the tokens of each tile. xrow/yrow map logical token ->
// row (nullptr: identity). ntiles_dev: tile count on the device (tiles beyond it are skipped); max_tiles bounds
// the grid. fp32 dequantized weights, fp32 accumulation.
void gemm_tiles(const DW& W, const float* X, int ldx, const int* xrow, float* Y, int ldy, const int* yrow,
                const GTile* tiles, const int* ntiles_dev, int max_tiles, int mode, cudaStream_t st, int bt = 64,
                int ks = 1, float* part = nullptr, size_t pstride = 0, int xrows = 0);

// SOLO_GEMM_H2 (default on): load-time check that every value of W decomposes exactly as d q - m (throws if not)
void gemm_h2_check(const DW& W, const char* name);

// dense: Y[T][ldy] (+)= W X for X [T][K]
void gemm(const DW& W, const float* X, float* Y, int T, int ldy, int mode, cudaStream_t st);

// MoE routing tables for prompt reading: pairs (t*n_used+slot) grouped by expert in (t, slot) order, and the
// 64-token tiles over them. pairs [T*n_used], tiles [T*n_used/64 + n_expert], ntiles [1].
void moe_build_tiles(const int* ids, int T, int n_used, int n_expert, int bt, int* pairs, int* toks, GTile* tiles, int* ntiles,
                     cudaStream_t st);
int moe_max_tiles(int T, int n_used, int n_expert, int bt = 64);
void gemm_init(int max_T);
void gemm_set_h2(int on);
void gemm_set_n(int on);
void gemm_set_dbg(int v);

// moe[t] = sum_slot w[t][slot] * yp[t*n_used + slot]
void moe_combine(const float* yp, const float* w, float* moe, int T, int n_used, int n_embd, cudaStream_t st);

}  // namespace solo
