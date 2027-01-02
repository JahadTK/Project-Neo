// Project Neo: weight matrices on the GPU and the matrix-vector products of decode.
#pragma once
#include "sample.h"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace neo {

// A weight in VRAM: ne0 = K (input), ne1 = M (output rows), ne2 = E (experts). Rows are contiguous, row_bytes apart.
struct DW {
    uint32_t type = 0;
    int64_t K = 0, M = 0, E = 1;
    const uint8_t* d = nullptr;
    size_t row_bytes = 0;
    size_t expert_bytes() const { return row_bytes * (size_t)M; }
};

// y[c][m] = sum_k W[m][k] x[c][k] for c < ncols (x and y column-major: column c at x + c*K, y + c*ldy).
// mode 0: y = W x; mode 1: y += W x. ncols in 1..matvec_max_cols(). fp32 activations, fp32 accumulation.
void matvec(const DW& W, const float* x, float* y, int ncols, int ldy, int mode, cudaStream_t st);
// the most columns one matvec call takes (wider windows are split by the caller)
int matvec_max_cols();

// rows [r0, r0+nr) only (used for the tied/split output head and tests)
void matvec_rows(const DW& W, int64_t r0, int64_t nr, const float* x, float* y, int ncols, int ldy, int mode,
                 cudaStream_t st);

// dequantize rows [r0, r0+nr) of W to fp32 (tests, and the dense path of prompt reading)
void dequant_rows(const DW& W, int64_t r0, int64_t nr, float* out, cudaStream_t st);

// two linked cards: the best of the draft words and its probability in one launch (matvec.cu, k_draft_out); rows [r0, r0 + nr) of W are this card's. words: in the first card's memory,
// 2,048 of them. false: a type it does not take
// the same from a 2-bit copy of those rows and the matrix' rows of the best ones only (draft2.cuh)
size_t draft2_words();  // bytes of draft_out2's words, one card (two: DuoLink has them)
size_t draft2_bytes(int rows);
void draft2_pack(const DW& W, int r0, int nr, const int* id, uint8_t* mem, cudaStream_t st);  // id: those rows' words
bool draft_out2(const DW& W, const uint8_t* copy, int r0, int nr, int nr_other, const float* x, unsigned long long* words, unsigned tag, int rank, int* tok, float* prob, cudaStream_t st, const uint8_t* tail = nullptr, const DW* all = nullptr, int nt = 0, int first = 0,
                const DraftDraw& dd = DraftDraw());  // dd: a sampled answer's draft
// the tail (draft2.cuh): rows id[0 .. n) of the whole matrix, into tail
size_t draft2_tail_bytes(int n);
void draft2_tail_pack(const DW& all, const int* id, int n, uint8_t* mem, cudaStream_t st);
bool draft_out(const DW& W, int r0, int nr, int nr_other, const float* x, unsigned long long* words, unsigned tag, int rank, int* tok, float* prob, cudaStream_t st);
// Two linked cards: the best words of a greedy step without all logits (rough.cuh): a 4-bit copy of a card's rows [r0, r0 + nr) of the output matrix
struct Rough {
    uint8_t* P = nullptr;
    float *se = nullptr, *x = nullptr;  // a scale and an error bound a row; the last step's inputs, for whole_logits
    unsigned long long* own = nullptr;
    int r0 = 0, nr = 0;
};
size_t rough_bytes(int V, bool one = false);  // one: one card, all rows (rough_best without in and out, up to 4 tokens)
bool rough_fits(uint32_t type, int64_t K);
void rough_pack(const DW& W, int r0, int nr, Rough& R, uint8_t* mem, cudaStream_t st);
bool rough_best(const DW& W, const Rough& R, const float* x, int T, unsigned long long* in, unsigned long long* out, unsigned tag, int rank, int* tok, cudaStream_t st, int first = 0);  // first: of x and tok, the step's token to begin with

}  // namespace neo

namespace neo {
// y[slot*M + r] = W_{ids[slot]}[r] . x[slot / xdiv], slot < nslots: rows of routed experts (W.E experts of M rows)
void matvec_experts(const DW& W, const int* ids, int nslots, const float* x, int xdiv, float* y, cudaStream_t st);
// allocate the split-K scratch up front (before any CUDA graph capture)
void matvec_init();
size_t matvec_vram();  // bytes matvec_init takes
// W x as split-K partial sums (P returned): part p of column c, row r at (*part)[(p*ncols + c)*M + r]
int matvec_partials(const DW& W, const float* x, int ncols, const float** part, cudaStream_t st);
}

namespace neo {
// lane-sliced layouts (ls.cuh): re-arrange a Q4_K/Q5_K/Q6_K/IQ4_XS matrix (K % 2048 == 0) in place; returns the new type
uint32_t ls_repack(uint32_t type, uint8_t* d, int64_t K, int64_t M, cudaStream_t st);
}
