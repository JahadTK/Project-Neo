// Project Neo test: lane-sliced matvec (ls.cuh) against the original layout on real tensors, ncols 1..8, fp32 and half2
// windows, plus timing of the single-column kernels. usage: test_ls MODEL.gguf
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/qtypes.h"
#include "../src/util.h"

#include <cmath>
#include <random>
#include <vector>

using namespace solo;

int main(int argc, char** argv) {
    GGUF g(argv[1]);
    matvec_init();
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx(8 * 8192);
    for (auto& v : hx) v = nd(rng);
    float *x, *y0, *y1;
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y0, (size_t)8 * 248320 * 4));
    CK(cudaMalloc(&y1, (size_t)8 * 248320 * 4));
    const char* names[] = {"blk.10.attn_qkv_gate.weight", "blk.0.attn_qkv_gate.weight", "blk.1.attn_qkv_gate.weight",
                           "blk.0.ssm_out.weight", "blk.10.ssm_out.weight", "blk.3.attn_output.weight",
                           "blk.3.attn_q.weight", "output.weight"};
    for (const char* n : names) {
        const GTensor* t = g.tensor(n);
        if (!t || !ls_of(t->type)) continue;
        DW o;
        o.type = t->type; o.K = t->ne[0]; o.M = t->ne[1]; o.row_bytes = row_bytes(t->type, t->ne[0]);
        uint8_t *d0, *d1;
        CK(cudaMalloc(&d0, t->nbytes + 256));
        CK(cudaMalloc(&d1, t->nbytes + 256));
        CK(cudaMemcpy(d0, t->data, t->nbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d1, t->data, t->nbytes, cudaMemcpyHostToDevice));
        o.d = d0;
        DW l = o;
        l.d = d1;
        l.type = ls_repack(t->type, d1, o.K, o.M, 0);
        const int M = (int)o.M;
        printf("%s %s K=%lld M=%d\n", n, qinfo(t->type).name, (long long)o.K, M);
        const int h2 = env_int("SOLO_HALF2", 1);  // launchers read it once: run the test with SOLO_HALF2=0 and =1
        {
            for (int nc = 1; nc <= 8; ++nc) {
                matvec(o, x, y0, nc, M, 0, 0);
                matvec(l, x, y1, nc, M, 0, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> a((size_t)nc * M), b((size_t)nc * M);
                CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost));
                double num = 0, den = 0;
                size_t worst = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double e = std::fabs(a[i] - b[i]);
                    if (e > num) { num = e; worst = i; }
                    den = std::max(den, (double)std::fabs(a[i]));
                }
                printf("  nc=%d %s: maxdiff/max %.2e (worst col %zu row %zu: %g vs %g)\n", nc, h2 ? "half2" : "fp32 ",
                       num / den, worst / M, worst % M, a[worst], b[worst]);
            }
        }
        auto tm = [&](const DW& w, int nc = 1) {
            for (int i = 0; i < 30; ++i) matvec(w, x, y0, nc, M, 0, 0);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int i = 0; i < 200; ++i) matvec(w, x, y0, nc, M, 0, 0);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms * 1000 / 200;
        };
        const float t0 = tm(o), t1 = tm(l);
        printf("  1 column: original %.1f us (%.0f GB/s), lane-sliced %.1f us (%.0f GB/s)\n", t0, t->nbytes / t0 / 1e3, t1,
               t->nbytes / t1 / 1e3);
        for (int nc : {2, 4, 8}) {
            const float a0 = tm(o, nc), a1 = tm(l, nc);
            printf("  %d columns: original %.1f us, lane-sliced %.1f us\n", nc, a0, a1);
        }
        cudaFree(d0);
        cudaFree(d1);
    }
    return 0;
}
