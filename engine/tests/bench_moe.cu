// Project Neo microbenchmark: the decode expert kernels (gate+up, down) of one layer, T tokens x 8 experts.
// usage: bench_moe MODEL.gguf LAYER [T]
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/util.h"

#include <algorithm>
#include <random>
#include <vector>

using namespace solo;

static DW up(const GTensor& t) {
    uint8_t* d;
    CK(cudaMalloc(&d, t.nbytes + 256));
    CK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    DW w;
    w.type = t.type;
    w.K = t.ne[0];
    w.M = t.ne[1];
    w.E = t.ne[2];
    w.d = d;
    w.row_bytes = row_bytes(t.type, t.ne[0]);
    return w;
}

int main(int argc, char** argv) {
    GGUF g(argv[1]);
    const int il = atoi(argv[2]);
    const int T = argc > 3 ? atoi(argv[3]) : 1;
    auto nm = [&](const char* s) { return fmt("blk.%d.%s", il, s); };
    DW gw = up(g.need(nm("ffn_gate_exps.weight"))), uw = up(g.need(nm("ffn_up_exps.weight"))),
       dw = up(g.need(nm("ffn_down_exps.weight")));
    std::mt19937 rng(7);
    std::vector<int> ids(T * 8);
    std::vector<float> wts(T * 8, 0.125f);
    for (int t = 0; t < T; ++t) {
        std::vector<int> p(256);
        for (int i = 0; i < 256; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < 8; ++k) ids[t * 8 + k] = p[k];
    }
    int* d_ids;
    float *d_w, *x, *h, *y;
    CK(cudaMalloc(&d_ids, ids.size() * 4));
    CK(cudaMalloc(&d_w, wts.size() * 4));
    CK(cudaMalloc(&x, (size_t)T * 2048 * 4));
    CK(cudaMalloc(&h, (size_t)T * 8 * 512 * 4));
    CK(cudaMalloc(&y, (size_t)T * 2048 * 4));
    CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(x, 0, (size_t)T * 2048 * 4));
    CK(cudaMemset(h, 0, (size_t)T * 8 * 512 * 4));
    // unique experts read
    std::vector<int> u(ids);
    std::sort(u.begin(), u.end());
    const int nu = (int)(std::unique(u.begin(), u.end()) - u.begin());
    const double gu_bytes = (double)nu * (gw.expert_bytes() + uw.expert_bytes());
    const double d_bytes = (double)nu * dw.expert_bytes();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 30; ++i) moe_gate_up(gw, uw, x, d_ids, h, T, 8, 0);
    cudaEventRecord(a);
    for (int i = 0; i < 100; ++i) moe_gate_up(gw, uw, x, d_ids, h, T, 8, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms1;
    cudaEventElapsedTime(&ms1, a, b);
    ms1 /= 100;
    for (int i = 0; i < 30; ++i) moe_down(dw, h, d_ids, d_w, y, T, 8, 0);
    cudaEventRecord(a);
    for (int i = 0; i < 100; ++i) moe_down(dw, h, d_ids, d_w, y, T, 8, 0);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms2;
    cudaEventElapsedTime(&ms2, a, b);
    ms2 /= 100;
    CK(cudaGetLastError());
    printf("layer %d T=%d (%d experts) gate+up %s: %.1f us %.0f GB/s | down %s: %.1f us %.0f GB/s | floor@700 %.1f us\n",
           il, T, nu, qinfo(gw.type).name, ms1 * 1e3, gu_bytes / ms1 / 1e6, qinfo(dw.type).name, ms2 * 1e3,
           d_bytes / ms2 / 1e6, (gu_bytes + d_bytes) / 700e3);
    return 0;
}
