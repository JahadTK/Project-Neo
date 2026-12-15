// bench_mvw: one dense weight matrix of the model through the decode kernels at n = 1..16 columns, as the engine runs them
// (lane-sliced layout, k_ls_mv1 for one column, k_ls_mvw for 2-8 in half2, two calls of 8 for 9-16), timed with events.
//
//   bench_mvw MODEL.gguf TENSOR [reps] [DUMP]      e.g. blk.0.attn_qkv_gate.weight
//
// DUMP: write each n's outputs (n x M floats, n = 1..16 in order) to this file, to compare kernels bit for bit.
// Columns per call: up to matvec_max_cols() (the engine's mm() splits wider windows the same way).
//
// Prints ms per call, ms per added column, and effective TFLOP/s (2 K M n flops) and GB/s (the matrix's bytes once).
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: bench_mvw MODEL.gguf TENSOR [reps] [DUMP]\n");
        return 2;
    }
    static Scratch sc;  // the scratch a model would own (scratch.h)
    set_current_scratch(&sc);
    GGUF g(argv[1]);
    const GTensor& t = g.need(argv[2]);
    const int reps = argc > 3 ? atoi(argv[3]) : 200;
    DW w;
    w.type = t.type;
    w.K = t.ne[0];
    w.M = t.ne[1];
    w.row_bytes = row_bytes(t.type, t.ne[0]);
    uint8_t* d;
    CK(cudaMalloc(&d, t.nbytes + 256));
    CK(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
    w.d = d;
    w.type = ls_repack(w.type, d, w.K, w.M, 0);  // as the engine lays it out at load
    matvec_init();
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t)16 * w.K);
    for (auto& v : hx) v = nd(rng);
    float *x, *y;
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMalloc(&y, (size_t)16 * w.M * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    printf("%s: type %u, K %lld, M %lld, %.1f MB\n", argv[2], w.type, (long long)w.K, (long long)w.M, t.nbytes / 1e6);
    printf("n,ms,ms_per_added_column,tflops,gbps\n");
    FILE* dump = argc > 4 ? fopen(argv[4], "wb") : nullptr;
    std::vector<float> hy((size_t)16 * w.M);
    const int cap = matvec_max_cols();
    double t1 = 0;
    for (int n = 1; n <= 16; ++n) {
        auto call = [&] {
            for (int c = 0; c < n; c += cap) matvec(w, x + (size_t)c * w.K, y + (size_t)c * w.M, std::min(cap, n - c), (int)w.M, 0, 0);
        };
        for (int i = 0; i < 10; ++i) call();
        CK(cudaEventRecord(a, 0));
        for (int i = 0; i < reps; ++i) call();
        CK(cudaEventRecord(b, 0));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        ms /= reps;
        if (n == 1) t1 = ms;
        printf("%d,%.4f,%.4f,%.2f,%.1f\n", n, ms, n > 1 ? (ms - t1) / (n - 1) : 0.0, 2.0 * w.K * w.M * n / (ms * 1e-3) / 1e12,
               t.nbytes / (ms * 1e-3) / 1e9);
        if (dump) {
            CK(cudaMemset(y, 0xff, (size_t)16 * w.M * 4));
            call();
            CK(cudaMemcpy(hy.data(), y, (size_t)n * w.M * 4, cudaMemcpyDeviceToHost));
            fwrite(hy.data(), 4, (size_t)n * w.M, dump);
        }
    }
    if (dump) fclose(dump);
    return 0;
}
