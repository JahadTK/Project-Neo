// Project Neo test: the grouped kernels for whole experts (wholek.cuh) against the kernels for one pair at a time: results and times,
// with random weights. gw_lab [distinct experts a window draws from]
#include "../src/gemm.h"
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace neo;
int main(int argc, char** argv) {
    const int pool = argc > 1 ? atoi(argv[1]) : 64;
    Scratch sc;
    set_current_scratch(&sc);
    std::mt19937 rng(1);
    const int L = 24, SETS = 32;
    struct Ty { const char* n; uint32_t t; int sb, chunk, doff; };
    const Ty ty[] = {{"I3L8", T_I3L8, 110, 220, 216}, {"2XXL", T_2XXL, 66, 132, 128}, {"2XSL", T_2XSL, 74, 148, 144}, {"2SL", T_2SL, 82, 164, 160}, {"3XXL", T_3XXL, 98, 196, 192}};
    float *x, *h, *h2, *y, *y2, *y3, *yp, *w;
    int* ids;
    void* tiles;
    const size_t P = 128;
    CK(cudaMalloc(&x, 16 * 2048 * 4)); CK(cudaMalloc(&h, P * 2048)); CK(cudaMalloc(&h2, P * 2048)); CK(cudaMalloc(&y, 16 * 2048 * 4)); CK(cudaMalloc(&y2, 16 * 2048 * 4)); CK(cudaMalloc(&y3, 16 * 2048 * 4));
    CK(cudaMalloc(&yp, P * 2048 * 4)); CK(cudaMalloc(&w, P * 4)); CK(cudaMalloc(&ids, SETS * P * 4)); CK(cudaMalloc(&tiles, moe_share_bytes()));
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> hx(16 * 2048), hw(P);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : hw) v = 0.1f + 0.05f * nd(rng);
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), P * 4, cudaMemcpyHostToDevice));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
    for (const Ty& t : ty) {
        const size_t rg = 8 * t.sb, rd = 2 * t.sb, eg = 256 * 512 * rg, ed = 256 * 2048 * rd;
        const int nl = (int)std::min<size_t>(L, ((size_t)1700 << 20) / (2 * eg + ed));
        std::vector<uint32_t> hv(eg / 4);
        for (auto& v : hv) v = rng();
        for (size_t c = 0; c < eg; c += t.chunk)
            for (int k = 0; k < 2; ++k) ((uint16_t*)((uint8_t*)hv.data() + c + t.doff))[k] = 0x1000 + rng() % 0x800;
        uint8_t* W;
        CK(cudaMalloc(&W, nl * (2 * eg + ed)));
        for (int l = 0; l < nl; ++l) for (int k = 0; k < 3; ++k) CK(cudaMemcpy(W + l * (2 * eg + ed) + k * eg, (uint8_t*)hv.data(), k < 2 ? eg : ed, cudaMemcpyHostToDevice));
        for (int l = 0; l < nl; ++l) CK(cudaMemcpy(W + l * (2 * eg + ed) + eg, (uint8_t*)hv.data() + eg / 2, eg / 2, cudaMemcpyHostToDevice));
        auto mk = [&](uint8_t* d, int64_t K, int64_t M) { DW a; a.type = t.t; a.K = K; a.M = M; a.E = 256; a.d = d; a.row_bytes = K / 256 * t.sb; return a; };
        for (int T : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
            std::vector<int> hi(SETS * P);
            double dist = 0;
            for (int s = 0; s < SETS; ++s) {
                std::vector<int> p(256), seen(256);
                for (int i = 0; i < 256; ++i) p[i] = i;
                std::shuffle(p.begin(), p.end(), rng);
                for (int k = 0; k < T; ++k) {
                    std::shuffle(p.begin(), p.begin() + pool, rng);
                    for (int i = 0; i < 8; ++i) hi[s * P + k * 8 + i] = p[i], seen[p[i]] = 1;
                }
                for (int v : seen) dist += v;
            }
            CK(cudaMemcpy(ids, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
            float ms[5];
            DW g, u, d;
            auto at = [&](int l) { uint8_t* b = W + l * (2 * eg + ed); g = mk(b, 2048, 512), u = mk(b + eg, 2048, 512), d = mk(b + 2 * eg, 512, 2048); };
            auto run = [&](int i, auto f) {
                ms[i] = 1e9;
                for (int r = 0; r < 12; ++r) {
                    CK(cudaDeviceSynchronize());
                    CK(cudaEventRecord(ea));
                    for (int l = 0; l < nl; ++l) at(l), f(ids + ((r * nl + l) % SETS) * P);
                    CK(cudaEventRecord(eb));
                    CK(cudaDeviceSynchronize());
                    float m;
                    CK(cudaEventElapsedTime(&m, ea, eb));
                    ms[i] = std::min(ms[i], m * 1000 / nl);
                }
            };
            run(0, [&](int* id) { moe_gate_up(g, u, x, id, h, T, 8, 0); });
            run(1, [&](int* id) { moe_share_list(x, id, T, tiles, 0); moe_share_gate_up(g, u, x, h2, tiles, T, 0); });
            run(2, [&](int* id) { moe_down(d, h, id, w, y, T, 8, 0); });
            run(4, [&](int* id) { moe_down(d, h, id, w, y3, T, 8, 0, true); });
            run(3, [&](int* id) { moe_share_list(x, id, T, tiles, 0); moe_share_gate_up(g, u, x, h2, tiles, T, 0); moe_share_down(d, h2, w, yp, y2, tiles, T, true, 0); });
            // results, on the same experts
            at(0);
            moe_gate_up(g, u, x, ids, h, T, 8, 0);
            moe_down(d, h, ids, w, y, T, 8, 0);
            CK(cudaMemset(h2, 0, P * 2048)); CK(cudaMemset(y2, 0, 16 * 2048 * 4));
            moe_share_list(x, ids, T, tiles, 0); moe_share_gate_up(g, u, x, h2, tiles, T, 0);
            moe_share_down(d, h2, w, yp, y2, tiles, T, true, 0);
            moe_down(d, h, ids, w, y3, T, 8, 0, true);
            CK(cudaDeviceSynchronize());
            std::vector<float> a(T * 4096), b(T * 4096), c(T * 2048), e(T * 2048), f(T * 2048);
            CK(cudaMemcpy(f.data(), y3, f.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(a.data(), h, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), h2, b.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c.data(), y, c.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(e.data(), y2, e.size() * 4, cudaMemcpyDeviceToHost));
            long bad = 0, bs = 0; double dm = 0, rm = 0, hs = 0;
            for (size_t i = 0; i < a.size(); ++i) bad += memcmp(&a[i], &b[i], 4) != 0, hs += std::fabs(a[i]);
            for (size_t i = 0; i < c.size(); ++i) bs += memcmp(&e[i], &f[i], 4) != 0, dm = std::max(dm, (double)std::fabs(c[i] - e[i])), rm = std::max(rm, (double)std::fabs(c[i]));
            printf("%-5s T %2d, %5.1f experts of %3d | gate/up %7.1f -> %7.1f us (%5.1f%%) | down %7.1f (by slots %7.1f) -> %7.1f us | all %5.1f%% | h: %ld of %zu differ (mean %.2g) | y: by slots and grouped, %ld of %zu differ; largest difference %.1e of %.1e\n", t.n, T,
                   dist / SETS, T * 8, ms[0], ms[1], 100 * (ms[1] / ms[0] - 1), ms[2], ms[4], ms[3] - ms[1], 100 * (ms[3] / (ms[0] + ms[2]) - 1), bad, a.size(), hs / a.size(), bs, c.size(), dm, rm);
            fflush(stdout);
        }
        CK(cudaFree(W));
    }
    return 0;
}
