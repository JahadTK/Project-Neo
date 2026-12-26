// Project Neo test: the shared expert and the router for a window (sharedw.cuh) against the kernels for a token: bits and times, random
// weights. sw_lab old.bin | sw_lab new.bin old.bin: the results are compared through a file (the switch NEO_SW is read once a process)
#include "../src/matvec.h"
#include "../src/ops.h"
#include "../src/qtypes.h"
#include "../src/scratch.h"
#include "../src/util.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace neo;
int main(int argc, char** argv) {
    const bool half = argc > 3;  // a third argument: a half of two cards
    Scratch sc;
    set_current_scratch(&sc);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0, 1);
    const int L = 24;
    const size_t rg = 8 * 272, rd = 2 * 272, one = 2 * 512 * rg + 2048 * rd + 256 * 2048 * 4 + 2048 * 4;
    std::vector<uint8_t> hv(one);
    for (size_t i = 0; i < 2 * 512 * rg + 2048 * rd; i += 272) {
        for (int k = 0; k < 256; k += 4) *(uint32_t*)&hv[i + k] = rng();
        for (int k = 0; k < 8; ++k) *(uint16_t*)&hv[i + 256 + 2 * k] = 0x1000 + rng() % 0x800;
    }
    for (size_t i = 2 * 512 * rg + 2048 * rd; i < one; i += 4) *(float*)&hv[i] = 0.02f * nd(rng);
    uint8_t* W;
    CK(cudaMalloc(&W, one * L));
    for (int l = 0; l < L; ++l) CK(cudaMemcpy(W + l * one, hv.data(), one, cudaMemcpyHostToDevice));
    std::vector<float> hx(16 * 2048);
    for (auto& v : hx) v = nd(rng);
    float *x, *h, *sg, *rl, *moe;
    CK(cudaMalloc(&x, 16 * 2048 * 4)); CK(cudaMalloc(&h, 16 * 512 * 4)); CK(cudaMalloc(&sg, 64)); CK(cudaMalloc(&rl, 16 * 256 * 4)); CK(cudaMalloc(&moe, 16 * 2048 * 4));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> all;
    for (int T = 1; T <= 16; ++T) {
        DW g, u, d, r;
        auto at = [&](int l) {
            uint8_t* p = W + l * one;
            auto mk = [&](uint32_t t, int64_t K, int64_t M, size_t rb, size_t room) { DW w; w.type = t; w.K = K; w.M = M; w.E = 1; w.d = p; w.row_bytes = rb; p += room; return w; };
            g = mk(T_Q8L, 2048, half ? 256 : 512, rg, 512 * rg), u = mk(T_Q8L, 2048, half ? 256 : 512, rg, 512 * rg), d = mk(T_Q8L, half ? 256 : 512, 2048, half ? 272 : rd, 2048 * rd), r = mk(T_F32, 2048, 256, 8192, 256 * 8192);
            return (const float*)p;
        };
        float us[2] = {1e9, 1e9};
        for (int k = 0; k < 2; ++k)
            for (int q = 0; q < 30; ++q) {
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(a));
                for (int l = 0; l < L; ++l) {
                    const float* ws = at(l);
                    if (k) shared_down_q8l(d, h, sg, moe, T, 0);
                    else shared_gu_router(g, u, ws, r, x, h, sg, rl, T, 0);
                }
                CK(cudaEventRecord(b));
                CK(cudaDeviceSynchronize());
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                us[k] = std::min(us[k], ms * 1000 / L);
            }
        CK(cudaMemset(moe, 0, 16 * 2048 * 4));
        shared_down_q8l(d, h, sg, moe, T, 0);
        CK(cudaDeviceSynchronize());
        float* ps[4] = {h, sg, rl, moe};
        const int ns[4] = {T * (half ? 256 : 512), T, T * 256, T * 2048};
        for (int k = 0; k < 4; ++k) {
            float* const p = ps[k];
            const int n = ns[k];
            const size_t o = all.size();
            all.resize(o + n);
            CK(cudaMemcpy(&all[o], p, n * 4, cudaMemcpyDeviceToHost));
        }
        printf("T %2d  gate/up + router %6.1f us  down %6.1f us\n", T, us[0], us[1]);
    }
    FILE* f = fopen(argv[1], "wb");
    fwrite(all.data(), 4, all.size(), f);
    fclose(f);
    if (argc > 2 && strcmp(argv[2], "-")) {
        std::vector<float> o(all.size());
        f = fopen(argv[2], "rb");
        const size_t n = fread(o.data(), 4, o.size(), f);
        fclose(f);
        size_t bad = n != o.size();
        double s = 0;
        for (size_t i = 0; i < n; ++i) bad += memcmp(&all[i], &o[i], 4) != 0, s += fabs(o[i]);
        printf("%zu of %zu values differ (mean size %.3g)\n", bad, all.size(), s / n);
    }
    return 0;
}
