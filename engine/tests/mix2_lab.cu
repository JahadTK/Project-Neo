// mix2_lab: k_hc_slice2 against k_hc_tail2 (two cards' mixers), one card with what the other would send there already: how far apart, and the time
#include "../src/hcslice2.cuh"
#include "../src/util.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace neo;
constexpr int NE = 2048, NM = 40, NR = 260, KD = 4 * NE;
constexpr size_t RBUP = 272, RBDI = (size_t)KD / 256 * 272, MUP = (size_t)4 * NE * RBUP, MDI = (size_t)NR * RBDI;
static void fill_q8l(std::vector<uint8_t>& v, size_t rows, size_t rb, float sc) {
    v.resize(rows * rb);
    for (size_t o = 0; o < v.size(); o += 272) {
        for (int i = 0; i < 256; ++i) v[o + i] = rand() & 255;
        for (int i = 0; i < 8; ++i) {
            const float f = sc * (.5f + rand() % 1000 / 1000.f);
            uint32_t b; memcpy(&b, &f, 4);
            const uint16_t h = (((b >> 23) & 255) - 112) << 10 | (b >> 13 & 1023);
            memcpy(&v[o + 256 + 2 * i], &h, 2);
        }
    }
}
static std::vector<float> rnd(size_t n, float a) { std::vector<float> v(n); for (auto& x : v) x = a * (rand() % 20001 / 10000.f - 1.f); return v; }
template <class T> static T* up(const std::vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 3000;
    std::vector<uint8_t> hup, hdi;
    fill_q8l(hup, (size_t)4 * NE * NM, RBUP, 2e-3f), fill_q8l(hdi, (size_t)NR * NM, RBDI, 2e-4f);
    uint8_t *dup = up(hup), *ddi = up(hdi);
    auto hres = rnd(5 * KD, 1.f), hout = rnd(5 * NE, 1.f), hinj = rnd(20, 1.f), hnw = rnd(KD, 1.f);
    float *out = up(hout), *nw = up(hnw), *ra = up(hres), *rb = up(hres), *ia = up(hinj), *ib = up(hinj), *ma = up(hout), *mb = up(hout), *xn = up(rnd(5 * KD, 0.f)), *pa = up(rnd(8 * 16 * NR, 0.f));
    typedef unsigned long long u64;
    constexpr size_t BX = 16 * (260 + 1024);
    u64 *bar = up(std::vector<u64>(1, 0)), *wd = up(std::vector<u64>(hct::S2_WORDS, 0)), *mail = up(std::vector<u64>(5 * NE, 0)), *oth = up(std::vector<u64>(BX, 0)), *mina = up(std::vector<u64>(BX, 0)), *minb = up(std::vector<u64>(BX, 0));
    unsigned* err = up(std::vector<unsigned>(1, 0));
    unsigned tag = 0;
    cudaStream_t st = 0;
    auto hm = rnd(5 * NE, 1.f), hb = rnd(BX, .3f);
    std::vector<u64> wm(hm.size()), wb(hb.size());
    auto post = [&]() {  // the other card's words, with this tag
        for (size_t i = 0; i < wm.size(); ++i) { uint32_t u; memcpy(&u, &hm[i], 4); wm[i] = (u64)tag << 32 | u; }
        for (size_t i = 0; i < wb.size(); ++i) { uint32_t u; memcpy(&u, &hb[i], 4); wb[i] = (u64)tag << 32 | u; }
        CK(cudaMemcpy(mail, wm.data(), wm.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(oth, wb.data(), wb.size() * 8, cudaMemcpyHostToDevice));
    };
    const int rank = argc > 2 ? atoi(argv[2]) : 0;
    auto tail = [&](int T, int m) {
#define A(n) case n: hct::k_hc_tail2<n, true, true, (n >= 2 && n <= 4)><<<56, hct::NTHR, 0, st>>>(ddi + m * MDI, RBDI, dup + m * MUP, RBUP, ra, out, ia, nw, xn, pa, ma, ia, NR, 1e-6f, bar, mail, mina, oth, tag, err, rank); break;
        switch (T) { A(1) A(2) A(3) A(4) }
    };
    auto slice = [&](int T, int m) {
#define F(n) case n: hct::k_hc_slice2<n><<<56, hct::NTHR, 0, st>>>(ddi + m * MDI, RBDI, dup + m * MUP, RBUP, rb, out, ib, nw, wd, mb, ib, NR, 1e-6f, mail, minb, oth, tag, err, rank); break;
        switch (T) { F(1) F(2) F(3) F(4) }
    };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    ++tag; post();
    for (int i = 0; i < 20000; ++i) tail(3, i % NM);
    for (int T = 1; T <= 4; ++T) {
        for (float* p : {ra, rb}) CK(cudaMemcpy(p, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
        for (float* p : {ia, ib}) CK(cudaMemcpy(p, hinj.data(), 80, cudaMemcpyHostToDevice));
        for (int i = 0; i < 3; ++i) { ++tag; post(); tail(T, i); slice(T, i); CK(cudaDeviceSynchronize()); }
        auto rel = [&](const std::vector<float>& x, const std::vector<float>& y) { double e = 0, z = 0; for (size_t i = 0; i < x.size(); ++i) e += (double)(x[i] - y[i]) * (x[i] - y[i]), z += (double)x[i] * x[i]; return std::sqrt(e / z); };
        auto fl = [&](const float* a, size_t n) { std::vector<float> x(n); CK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost)); return x; };
        auto wo = [&](const u64* a, size_t n) { std::vector<u64> w(n); CK(cudaMemcpy(w.data(), a, n * 8, cudaMemcpyDeviceToHost)); std::vector<float> x(n); for (size_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t)w[i]; memcpy(&x[i], &u, 4); } return x; };
        printf("%d tokens, apart: residual %.1e, sums sent %.1e, mixed %.1e, mixed sent %.1e, inject %.1e\n", T, rel(fl(ra, T * KD), fl(rb, T * KD)), rel(wo(mina, T * NR), wo(minb, T * NR)), rel(fl(ma, T * NE), fl(mb, T * NE)),
               rel(wo(mina + 16 * NR, T * 1024), wo(minb + 16 * NR, T * 1024)), rel(fl(ia, T * 4), fl(ib, T * 4)));
        // time: every launch with a number of its own; what comes from the other card has to have it too, so the kernels get it in one stream with a refill between
        const int iters = 300;
        double us[2] = {};
        std::vector<double> a[2];
        double sa[7] = {};
        for (int i = 0; i < iters; ++i)
            for (int v = 0; v < 2; ++v) {
                ++tag; post();
                for (int k = 0; k < 40; ++k) v || k ? (void)0 : (void)0;
                CK(cudaEventRecord(e0, st)); v ? slice(T, i % NM) : tail(T, i % NM); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); a[v].push_back(ms * 1e3);
#ifdef HCT_TS
                if (v) {
                    unsigned long long h[64 * 8], z = ~0ull;
                    CK(cudaMemcpyFromSymbol(h, hct::g_ts, sizeof(h)));
                    for (int b = 0; b < 56; ++b) z = std::min(z, h[b * 8]);
                    for (int k = 0; k < 7; ++k) { double hi = 0; for (int b = 0; b < 56; ++b) hi = std::max(hi, (h[b * 8 + k] - z) * 1e-3); sa[k] += hi / iters; }
                }
#endif
            }
        for (int v = 0; v < 2; ++v) std::sort(a[v].begin(), a[v].end()), us[v] = a[v][iters / 2];
        unsigned er; CK(cudaMemcpy(&er, err, 4, cudaMemcpyDeviceToHost));
        printf("          k_hc_tail2 %.1f us, k_hc_slice2 %.1f us (%.2fx)%s\n", us[0], us[1], us[0] / us[1], er ? " | WAITED IN VAIN" : "");
#ifdef HCT_TS
        static const char* nm[7] = {"start", "slice", "normed", "down done", "rows added", "values back", "up done"};
        for (int k = 0; k < 7; ++k) printf(" %s %.1f |", nm[k], sa[k]);
        printf("\n");
#endif
        fflush(stdout);
    }
    CK(cudaGetLastError());
}
