// Project Neo microbenchmark: matvec bandwidth per weight type on real tensors of the model.
// usage: bench_mv MODEL.gguf [ncols]
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/qtypes.h"
#include "../src/util.h"

#include <map>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    GGUF g(argv[1]);
    const int nc = argc > 2 ? atoi(argv[2]) : 1;
    std::vector<std::string> extra(argv + std::min(argc, 3), argv + argc);
    std::vector<std::string> names = {"blk.0.attn_qkv_gate.weight", "blk.1.attn_qkv_gate.weight",
                                      "blk.8.attn_qkv_gate.weight", "blk.0.ssm_out.weight",
                                      "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight",
                                      "output.weight", "blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight",
                                      "blk.2.ffn_down_exps.weight", "blk.3.ffn_gate_exps.weight",
                                      "blk.0.ffn_down_exps.weight", "blk.8.ffn_down_exps.weight",
                                      "blk.12.ffn_gate_exps.weight", "blk.0.ssm_beta_alpha.weight",
                                      "blk.3.attn_k.weight", "blk.0.ffn_gate_inp.weight"};
    float *x, *y;
    CK(cudaMalloc(&x, 8 * 8192 * 4));
    CK(cudaMalloc(&y, (size_t)8 * 248320 * 4));
    CK(cudaMemset(x, 0, 8 * 8192 * 4));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    if (!extra.empty()) names = extra;
    for (auto& n : names) {
        const GTensor* t = g.tensor(n);
        if (!t) continue;
        uint8_t* d;
        CK(cudaMalloc(&d, t->nbytes));
        CK(cudaMemcpy(d, t->data, t->nbytes, cudaMemcpyHostToDevice));
        DW w;
        w.type = t->type;
        w.K = t->ne[0];
        w.M = t->ne[1];
        w.E = t->ne[2];
        w.d = d;
        w.row_bytes = row_bytes(t->type, t->ne[0]);
        // experts: one expert's worth of rows x 8 (what one token reads)
        int64_t rows = w.E > 1 ? w.M * 8 : w.M;
        const size_t bytes = rows * w.row_bytes;
        matvec_rows(w, 0, rows, x, y, nc, (int)rows, 0, 0);
        for (int i = 0; i < 20; ++i) matvec_rows(w, 0, rows, x, y, nc, (int)rows, 0, 0);
        cudaEventRecord(a);
        const int it = 50;
        for (int i = 0; i < it; ++i) matvec_rows(w, 0, rows, x, y, nc, (int)rows, 0, 0);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        ms /= it;
        printf("%-34s %-8s K=%5lld rows=%7lld %8.1f KB  %7.1f us  %6.1f GB/s\n", n.c_str(), qinfo(t->type).name,
               (long long)w.K, (long long)rows, bytes / 1024.0, ms * 1000, bytes / ms / 1e6);
        cudaFree(d);
    }
    return 0;
}
