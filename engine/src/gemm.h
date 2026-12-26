// Project Neo: weight GEMMs for prompt reading (many tokens per weight read).
#pragma once
#include "matvec.h"

namespace neo {

// A tile of up to 64 tokens that share one expert: logical tokens [start, start+cnt) of a pair list.
struct GTile {
    int e, start, cnt;
};

// Y[yrow(i)][m] (+)= sum_k W_e[m][k] X[xrow(i)][k] for the tokens of each tile. xrow/yrow map logical token ->
// row (nullptr: identity). ntiles_dev: tile count on the device (tiles beyond it are skipped); max_tiles bounds
// the grid. fp32 dequantized weights, fp32 accumulation.
void gemm_tiles(const DW& W, const float* X, int ldx, const int* xrow, float* Y, int ldy, const int* yrow,
                const GTile* tiles, const int* ntiles_dev, int max_tiles, int mode, cudaStream_t st, int bt = 64,
                int ks = 1, float* part = nullptr, size_t pstride = 0, int xrows = 0, bool prep = true);
// prep = false, reuse = true (gemm): X is unchanged since the last GEMM on it, or since hc_post_norm_prep wrote it; if its fp16
// form is still there it is used as it is (NEO_XH_REUSE=0: always made again)

// NEO_GEMM_H2 (default on): load-time check that every value of W decomposes exactly as d q - m (throws if not)
void gemm_h2_check(const DW& W, const char* name);

// dense: Y[T][ldy] (+)= W X for X [T][K]
int gemm_row_cap(const DW& W);
void gemm(const DW& W, const float* X, float* Y, int T, int ldy, int mode, cudaStream_t st, bool reuse = false, int like = 0);
// like: K is split (which decides the order of the sums) as for that many rows, of which these are a part
bool gemm_h2_takes(const DW& W, int rows);  // the half2 GEMM runs W on this many rows of X in one call

// MoE routing tables for prompt reading: pairs (t*n_used+slot) grouped by expert in (t, slot) order, and the
// 64-token tiles over them. pairs [T*n_used], tiles [T*n_used/64 + n_expert], ntiles [1].
void moe_build_tiles(const int* ids, int T, int n_used, int n_expert, int bt, int* pairs, int* toks, GTile* tiles, int* ntiles,
                     cudaStream_t st);
int moe_max_tiles(int T, int n_used, int n_expert, int bt = 64);
// test (NEO_DEBUG_STALE=1): n floats (or halves: bytes) that a kernel leaves out, since nothing should read them there, are filled with
// numbers that are none. What still reads them then shows at once, whatever the length of the prompt
void stale(const void* p, size_t bytes, cudaStream_t st);
void stale2d(const void* p, size_t pitch, size_t width, size_t rows, cudaStream_t st);
// split tile list: ntiles[0] tiles of up to bt tokens, then ntiles[1] tiles of up to cut tokens from tiles + moe_mix_off;
// the tiles array needs moe_mix_off(...) + n_expert entries, ntiles two ints
int moe_mix_off(int T, int n_used, int n_expert, int bt);
bool gemm_small_ok(const DW& W);  // gemm_tiles with bt = 8 runs k_gemmS (half2 GEMM on, xrow and yrow given)
void moe_build_tiles_mixed(const int* ids, int T, int n_used, int n_expert, int bt, int cut, int* pairs, int* toks, GTile* tiles,
                           int* ntiles, cudaStream_t st);
// kpart: scratch of gemm_kpart_bytes() that no launch from 17 tokens up needs otherwise; null = allocate it
void gemm_init(int max_T, void* kpart = nullptr);
size_t gemm_kpart_bytes();
size_t gemm_vram(int max_T);  // bytes gemm_init takes when kpart is given
void gemm_set_h2(int on);
void gemm_set_n(int on);
void gemm_set_dbg(int v);
// k_gemmC (gemmc.cuh) for: 1 the dense lane-sliced types (NEO_GN_C), 2 Q8L (NEO_GN_CQ), 4 the experts (NEO_GN_CE); -1: the
// environment's. Same results, bit for bit, with any of them.
void gemm_set_c(int mask);
bool gemm_c_expert(const DW& W);
bool gemm_takes_halves();  // expert tiles of 64 tokens of W run in k_gemmC

// moe[t] = sum_slot w[t][slot] * yp[t*n_used + slot]
void moe_combine_shared(const float* yp, const float* w, const float* sh, const float* sg, float* moe, int T, int n_embd, cudaStream_t st);  // 8 experts a token
void moe_combine(const float* yp, const float* w, float* moe, int T, int n_used, int n_embd, cudaStream_t st);

}  // namespace neo
