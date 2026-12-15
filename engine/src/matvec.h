// Project Neo: weight matrices on the GPU and the matrix-vector products of decode.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace solo {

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

}  // namespace solo

namespace solo {
// y[slot*M + r] = W_{ids[slot]}[r] . x[slot / xdiv], slot < nslots: rows of routed experts (W.E experts of M rows)
void matvec_experts(const DW& W, const int* ids, int nslots, const float* x, int xdiv, float* y, cudaStream_t st);
// allocate the split-K scratch up front (before any CUDA graph capture)
void matvec_init();
size_t matvec_vram();  // bytes matvec_init takes
// W x as split-K partial sums (P returned): part p of column c, row r at (*part)[(p*ncols + c)*M + r]
int matvec_partials(const DW& W, const float* x, int ncols, const float** part, cudaStream_t st);
}

namespace solo {
// lane-sliced layouts (ls.cuh): re-arrange a Q4_K/Q5_K/Q6_K/IQ4_XS matrix (K % 2048 == 0) in place; returns the new type
uint32_t ls_repack(uint32_t type, uint8_t* d, int64_t K, int64_t M, cudaStream_t st);
}
