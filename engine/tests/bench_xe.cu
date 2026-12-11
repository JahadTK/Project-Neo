// Project Neo microbenchmark: decode expert gate+up (IQ3_S / I3L), T tokens x 8 experts, rotating expert sets so the
// weights come from DRAM (64 sets of 8 random experts, ~7 MB per call, 4 MB L2).
// usage: bench_xe MODEL.gguf LAYER [T] [variant-mask]
#include "../src/dequant.cuh"
#include "../src/gguf.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/util.h"
#include "../src/i3l.cuh"
#include "../src/dot.cuh"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace solo;

#include "xe_proto.cuh"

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
static DW to_i3l(const DW& a) {
    uint8_t* d;
    CK(cudaMalloc(&d, a.expert_bytes() * a.E + 256));
    CK(cudaMemcpy(d, a.d, a.expert_bytes() * a.E, cudaMemcpyDeviceToDevice));
    DW w = a;
    w.d = d;
    w.type = i3l_repack(d, a.K, a.M * a.E, 0);
    return w;
}

int main(int argc, char** argv) {
    GGUF g(argv[1]);
    const int il = atoi(argv[2]);
    const int T = argc > 3 ? atoi(argv[3]) : 1;
    const unsigned mask = argc > 4 ? (unsigned)strtoul(argv[4], 0, 0) : 0xffffffffu;
    auto nm = [&](const char* s) { return fmt("blk.%d.%s", il, s); };
    DW gw = up(g.need(nm("ffn_gate_exps.weight"))), uw = up(g.need(nm("ffn_up_exps.weight"))),
       dw = up(g.need(nm("ffn_down_exps.weight")));
    const bool i3 = gw.type == T_IQ3_S;
    DW gl, ul, dl;
    if (i3) {
        gl = to_i3l(gw);
        ul = to_i3l(uw);
    }
    if (dw.type == T_IQ3_S) dl = to_i3l(dw);
    const int NS = 64;
    std::mt19937 rng(7);
    std::vector<int> ids(NS * T * 8);
    for (int s = 0; s < NS * T; ++s) {
        std::vector<int> p(256);
        for (int i = 0; i < 256; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int k = 0; k < 8; ++k) ids[s * 8 + k] = p[k];
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t)T * 2048), hh((size_t)T * 8 * 512), hw(NS * T * 8);
    for (auto& v : hx) v = nd(rng) * 0.05f;
    for (auto& v : hh) v = nd(rng) * 0.02f;
    for (auto& v : hw) v = 0.05f + 0.2f * std::fabs(nd(rng));
    int* d_ids;
    float *d_w, *x, *h, *h2, *y, *y2, *hin;
    CK(cudaMalloc(&d_ids, ids.size() * 4));
    CK(cudaMalloc(&d_w, hw.size() * 4));
    CK(cudaMalloc(&x, hx.size() * 4));
    CK(cudaMalloc(&h, hh.size() * 4));
    CK(cudaMalloc(&h2, hh.size() * 4));
    CK(cudaMalloc(&hin, hh.size() * 4));
    CK(cudaMalloc(&y, (size_t)T * 2048 * 4));
    CK(cudaMalloc(&y2, (size_t)T * 2048 * 4));
    CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hin, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice));
    const double gu_bytes = 8.0 * T * (gw.expert_bytes() + uw.expert_bytes());  // upper bound (distinct per token)
    const double d_bytes = 8.0 * T * dw.expert_bytes();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    auto timeit = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f(i % NS);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        const int N = 256;
        for (int i = 0; i < N; ++i) f(i % NS);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        CK(cudaGetLastError());
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        return ms * 1e3 / N;
    };
    auto cmp = [&](const float* A, const float* B, size_t n) {
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), A, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), B, n * 4, cudaMemcpyDeviceToHost));
        double mx = 0, ref = 0;
        size_t ndiff = 0;
        for (size_t i = 0; i < n; ++i) {
            mx = std::max(mx, (double)std::fabs(ha[i] - hb[i]));
            ref = std::max(ref, (double)std::fabs(ha[i]));
            ndiff += ha[i] != hb[i];
        }
        printf("    max|diff| %.3g (max|ref| %.3g), %zu of %zu differ\n", mx, ref, ndiff, n);
    };
    printf("layer %d T=%d gate/up %s down %s\n", il, T, qinfo(gw.type).name, qinfo(dw.type).name);
    // ---- gate/up
    const float t0 = timeit([&](int s) { moe_gate_up(gw, uw, x, d_ids + s * T * 8, h, T, 8, 0); });
    printf("  gu ref  (k_moe_gate_up): %6.1f us %4.0f GB/s\n", t0, gu_bytes / t0 / 1e3);
    if (mask & 1024) xg_variants(gw, uw, x, d_ids, h, h2, T, timeit, cmp, gu_bytes);
    if (i3) {
        if (mask & 1) {
            const float t1 = timeit([&](int s) { moe_gate_up(gl, ul, x, d_ids + s * T * 8, h2, T, 8, 0); });
            printf("  gu I3L  (k_gu_i3l):      %6.1f us %4.0f GB/s\n", t1, gu_bytes / t1 / 1e3);
            cmp(h, h2, hh.size());
        }
        xe_variants_gu(gl, ul, x, d_ids, h, h2, T, NS, mask, timeit, cmp, gu_bytes);
    }
    auto to_d2l = [&](const DW& a) {
        DW w = a;
        uint8_t* d;
        CK(cudaMalloc(&d, a.expert_bytes() * a.E + 256));
        CK(cudaMemcpy(d, a.d, a.expert_bytes() * a.E, cudaMemcpyDeviceToDevice));
        w.d = d;
        w.type = d2l_repack(a.type, d, a.K, a.M * a.E, 0);
        return w;
    };
    if (d2l_of(gw.type)) {
        const DW g2 = to_d2l(gw), u2 = to_d2l(uw);
        const float t1 = timeit([&](int s) { moe_gate_up(g2, u2, x, d_ids + s * T * 8, h2, T, 8, 0); });
        printf("  gu D2L  (k_xf_gu):       %6.1f us %4.0f GB/s\n", t1, gu_bytes / t1 / 1e3);
        cmp(h, h2, hh.size());
    }
    // ---- down
    CK(cudaMemcpy(h, hin, hh.size() * 4, cudaMemcpyDeviceToDevice));
    const float t2 = timeit([&](int s) { moe_down(dw, h, d_ids + s * T * 8, d_w + s * T * 8, y, T, 8, 0); });
    printf("  dn ref  (k_moe_down):    %6.1f us %4.0f GB/s\n", t2, d_bytes / t2 / 1e3);
    if (d2l_of(dw.type)) {
        const DW d2 = to_d2l(dw);
        const float t3 = timeit([&](int s) { moe_down(d2, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, 8, 0); });
        printf("  dn D2L  (k_xf_dn):       %6.1f us %4.0f GB/s\n", t3, d_bytes / t3 / 1e3);
        cmp(y, y2, (size_t)T * 2048);
    }
    if (dw.type == T_IQ3_S) {
        if (mask & 1) {
            const float t3 = timeit([&](int s) { moe_down(dl, h, d_ids + s * T * 8, d_w + s * T * 8, y2, T, 8, 0); });
            printf("  dn I3L8 (k_dn_i3l):      %6.1f us %4.0f GB/s\n", t3, d_bytes / t3 / 1e3);
            cmp(y, y2, (size_t)T * 2048);
        }
        xe_variants_dn(dl, h, d_ids, d_w, y, y2, T, NS, mask, timeit, cmp, d_bytes);
    }
    return 0;
}
