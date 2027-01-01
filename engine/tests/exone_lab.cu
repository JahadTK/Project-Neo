// exone_lab: k_ex_one (exone.cuh) against k_kq_gu4 + k_kq_dn4 + k_sw_dn256: results and time, 1 to 4 tokens. 16 layers' experts of each pair of formats, the choices
// of a real text (NEO_DUMP_EIDS). usage: exone_lab EIDS [tokens] [launches]. Only the engine's trace decides; this is for comparing forms of the kernel
#include "warm.h"
#include "../src/mailput.cuh"
#include "../src/util.h"
#include "../src/gemm.h"
#include "../src/dequant.cuh"
#include "../src/dot.cuh"
#include "../src/q8l.cuh"
#include "../src/ls.cuh"
#include "../src/hctail2.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <map>
#include <vector>
#define NEO_TIMING
namespace neo { namespace {
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
#include "../src/kq.cuh"
#include "../src/kqwin.cuh"
#ifndef XOFILE
#define XOFILE "../src/exone.cuh"
#endif
#include XOFILE
#include "../src/sharedw.cuh"
__global__ void k_noise(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v = (uint32_t)i * 2654435761u ^ seed;
        v ^= v >> 15, v *= 2246822519u, v ^= v >> 13, v *= 3266489917u, v ^= v >> 16;
        p[i] = v;
    }
}
// rows' scales: halves that are numbers, at `at` (and at + 2) of every sb bytes
__global__ void k_scales(uint8_t* p, size_t rows, int rb, int sb, int at, int two) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < rows * (rb / sb); i += (size_t)gridDim.x * blockDim.x) {
        uint8_t* q = p + i / (rb / sb) * rb + i % (rb / sb) * sb + at;
        *(uint16_t*)q = 0x0c00 + (i * 7919) % 900;
        if (two) *(uint16_t*)(q + 2) = 0x1400 + (i * 104729) % 900;
    }
}
}}
using namespace neo;
template <class T> static T* dev(size_t n) { T* d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemset(d, 0, n * sizeof(T))); return d; }
static int g_same = 0;  // 1: always the same layer and choice, all of it in the L2 cache: what the arithmetic alone takes
template <int TG, int TD, int NT> void run(const char* name, const std::vector<std::vector<int>>& ids, int iters) {
    constexpr int NL = 16, EX = 256, M = 2048;
    constexpr size_t rg = kq_rb_gu<TG>(), rd = kq_rb_dn<TD>(), GB = rg * KQ_M * EX, DB = rd * M * EX;
    static uint8_t *Wg = nullptr, *Wd, *Ws;
    static float *x, *w, *hs, *sg, *h, *y0, *y1, *hid;
    static int* did;
    static std::map<int, int> none;
    cudaStream_t st = 0;
    Wg = dev<uint8_t>(NL * 2 * GB), Wd = dev<uint8_t>(NL * DB), Ws = dev<uint8_t>((size_t)NL * M * 272);
    k_noise<<<2048, 256, 0, st>>>((uint32_t*)Wg, NL * 2 * GB / 4, 1), k_noise<<<2048, 256, 0, st>>>((uint32_t*)Wd, NL * DB / 4, 2), k_noise<<<2048, 256, 0, st>>>((uint32_t*)Ws, (size_t)NL * M * 272 / 4, 3);
    k_scales<<<2048, 256, 0, st>>>(Wg, (size_t)NL * 2 * KQ_M * EX, (int)rg, sb_bytes<TG>(), 0, 1);
    k_scales<<<2048, 256, 0, st>>>(Wd, (size_t)NL * M * EX, (int)rd, (int)rd, TD == T_Q6_K ? 208 : 0, TD != T_Q6_K);
    for (int k = 0; k < 8; ++k) k_scales<<<256, 256, 0, st>>>(Ws, (size_t)NL * M, 272, 272, 256 + 2 * k, 0);
    std::vector<float> hx(NT * 2048 + 4096);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(i * 1.7f) * (1 + i % 13);
    x = dev<float>(hx.size()), w = dev<float>(64), hs = dev<float>(8 * 256), sg = dev<float>(8), h = dev<float>(64 * KQ_M), y0 = dev<float>(8 * M), y1 = dev<float>(8 * M), hid = dev<float>(XO_WORDS + 4);
    CK(cudaMemcpy(x, hx.data(), NT * 2048 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hs, hx.data() + 100, 8 * 256 * 4, cudaMemcpyHostToDevice));
    std::vector<float> hw(64); for (int i = 0; i < 64; ++i) hw[i] = .05f + .02f * (i % 8);
    CK(cudaMemcpy(w, hw.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sg, hw.data(), 32, cudaMemcpyHostToDevice));
    CK(cudaMemset(hid, 0xff, XO_WORDS * 4));
    const int NI = (int)ids.size();
    did = dev<int>((size_t)NI * 8 * NT);
    double uniq = 0;
    for (int i = 0; i < NI; ++i) {
        CK(cudaMemcpy(did + i * 8 * NT, ids[i].data(), 32 * NT, cudaMemcpyHostToDevice));
        std::map<int, int> m; for (int e : ids[i]) m[e]++;
        uniq += m.size();
    }
    unsigned tag = 0;
    unsigned* err = (unsigned*)(hid + XO_WORDS);
    int set = 0;
    const int blk = 112 / NT;
    auto old = [&](int i) {
        const int l = g_same ? 0 : i % NL; const int* id = did + (size_t)(g_same ? 0 : i % NI) * 8 * NT;
        k_kq_gu4<TG, 2><<<dim3(blk, NT), KQ_NW * 32, 0, st>>>(Wg + 2 * l * GB, Wg + (2 * l + 1) * GB, x, id, h);
        k_kq_dn4<TD><<<dim3(blk, NT), KQ_NW * 32, 0, st>>>(Wd + l * DB, h, id, w, y0);
        k_sw_dn256<NT><<<(M + 2 * SW_NW - 1) / (2 * SW_NW), SW_NW * 32, 0, st>>>(Ws + (size_t)l * M * 272, 272, M, hs, sg, y0, nullptr, 0);
    };
    auto one = [&](int i) {
        const int l = g_same ? 0 : i % NL; const int* id = did + (size_t)(g_same ? 0 : i % NI) * 8 * NT;
        constexpr size_t half = XO_WORDS / 2;
        k_ex_one<TG, TD, NT, false><<<XO_B, XO_NW * 32, 0, st>>>(Wg + 2 * l * GB, Wg + (2 * l + 1) * GB, Wd + l * DB, x, id, w, Ws + (size_t)l * M * 272, 272, hs, sg, hid + set * half, hid + (1 - set) * half, (int)half, y1, nullptr, ++tag, err);
        set ^= 1;
    };
    double worst = 0;
    for (int i = 0; i < 6; ++i) {
        old(i), one(i);
        CK(cudaDeviceSynchronize());
        std::vector<float> a(NT * M), b(NT * M);
        CK(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost));
        double e = 0, z = 0;
        for (size_t k = 0; k < a.size(); ++k) e += (double)(a[k] - b[k]) * (a[k] - b[k]), z += (double)a[k] * a[k];
        worst = std::max(worst, std::sqrt(e / z));
        if (!(e / z < 1e-8)) worst = 1;
    }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    float us[2];
    for (int v = 0; v < 2; ++v) {
        for (int i = 0; i < 500; ++i) v ? one(i) : old(i);
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < iters; ++i) v ? one(i) : old(i);
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&us[v], e0, e1)); us[v] *= 1e3f / iters;
    }
    double a[6][2] = {};
    const int R = 300;
    for (int r = 0; r < R; ++r) {
        unsigned long long hb[56 * 8], z = ~0ull;
        for (int k = 0; k < 8; ++k) one(8 * r + k);  // the stamps are the last one's: code and addresses are at hand, as in a step
        CK(cudaDeviceSynchronize()); CK(cudaMemcpyFromSymbol(hb, xo_ts, sizeof(hb)));
        for (int b = 0; b < 56; ++b) z = std::min(z, hb[b * 8]);
        for (int k = 0; k < 6; ++k) { double lo = 1e30, hi = 0; for (int b = 0; b < 56; ++b) lo = std::min(lo, (hb[b * 8 + k] - z) * 1e-3), hi = std::max(hi, (hb[b * 8 + k] - z) * 1e-3); a[k][0] += lo / R, a[k][1] += hi / R; }
    }
    unsigned er; CK(cudaMemcpy(&er, err, 4, cudaMemcpyDeviceToHost));
    printf("%s, %d tokens, %.1f of %d experts different: three launches %.1f us, one %.1f (%.2fx), apart %.0e%s | list %.1f-%.1f gate/up %.1f-%.1f hidden %.1f-%.1f down %.1f-%.1f\n", name, NT, uniq / NI, 8 * NT, us[0], us[1], us[0] / us[1], worst,
           er ? " WAITED IN VAIN" : "", a[1][0], a[1][1], a[2][0], a[2][1], a[3][0], a[3][1], a[4][0], a[4][1]);
    fflush(stdout);
    for (void* p : {(void*)Wg, (void*)Wd, (void*)Ws, (void*)x, (void*)w, (void*)hs, (void*)sg, (void*)h, (void*)y0, (void*)y1, (void*)hid, (void*)did}) CK(cudaFree(p));
}
// EX: do a token's hidden values and results have the same bits in a launch of 2 as in one of 8? usage: exone_lab EIDS bits
template <int TG, int TD> int bits(const char* name, const std::vector<std::vector<int>>& ids) {
    constexpr int EX = 256, M = 2048;
    constexpr size_t rg = kq_rb_gu<TG>(), rd = kq_rb_dn<TD>(), GB = rg * KQ_M * EX, DB = rd * M * EX, half = XO_WORDS / 2;
    cudaStream_t st = 0;
    uint8_t *Wg = dev<uint8_t>(2 * GB), *Wd = dev<uint8_t>(DB), *Ws = dev<uint8_t>((size_t)M * 272);
    k_noise<<<2048, 256, 0, st>>>((uint32_t*)Wg, 2 * GB / 4, 1), k_noise<<<2048, 256, 0, st>>>((uint32_t*)Wd, DB / 4, 2), k_noise<<<2048, 256, 0, st>>>((uint32_t*)Ws, (size_t)M * 272 / 4, 3);
    k_scales<<<2048, 256, 0, st>>>(Wg, (size_t)2 * KQ_M * EX, (int)rg, sb_bytes<TG>(), 0, 1);
    k_scales<<<2048, 256, 0, st>>>(Wd, (size_t)M * EX, (int)rd, (int)rd, TD == T_Q6_K ? 208 : 0, TD != T_Q6_K);
    for (int k = 0; k < 8; ++k) k_scales<<<256, 256, 0, st>>>(Ws, (size_t)M, 272, 272, 256 + 2 * k, 0);
    std::vector<float> hx(8 * 2048), hw(64);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(i * 1.7f) * (1 + i % 13);
    for (int i = 0; i < 64; ++i) hw[i] = .05f + .0217f * (i % 11);
    float *x = dev<float>(8 * 2048), *w = dev<float>(64), *hs = dev<float>(8 * 256), *sg = dev<float>(8), *y = dev<float>(8 * M), *hid = dev<float>(XO_WORDS + 4);
    int* did = dev<int>(64);
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(hs, hx.data() + 100, 8 * 256 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w, hw.data(), 256, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sg, hw.data(), 32, cudaMemcpyHostToDevice));
    unsigned tag = 0;
    int bad = 0;
    for (int i = 0; i < 4; ++i) {
        CK(cudaMemcpy(did, ids[i].data(), 256, cudaMemcpyHostToDevice));
        std::vector<float> r[2], q[2];
        auto go = [&](auto nt, int v) {
            constexpr int NT = decltype(nt)::value;
            CK(cudaMemset(hid, 0xff, XO_WORDS * 4));
            k_ex_one<TG, TD, NT, true><<<XO_B, XO_NW * 32, 0, st>>>(Wg, Wg + GB, Wd, x, did, w, Ws, 272, hs, sg, hid, hid + half, 0, y, nullptr, ++tag, (unsigned*)(hid + XO_WORDS));
            r[v].resize(NT * M), q[v].resize(NT * 8 * KQ_M);
            CK(cudaMemcpy(r[v].data(), y, r[v].size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(q[v].data(), hid, q[v].size() * 4, cudaMemcpyDeviceToHost));
            if (!v) return;
            long dr = 0, dq = 0;
            for (size_t k = 0; k < r[1].size(); ++k) dr += memcmp(&r[0][k], &r[1][k], 4) != 0;
            for (size_t k = 0; k < q[1].size(); ++k) dq += memcmp(&q[0][k], &q[1][k], 4) != 0;
            if (dr || dq || !i) printf("%s, %d tokens against 8: hidden %ld of %zu differ, results %ld of %zu\n", name, NT, dq, q[1].size(), dr, r[1].size());
            bad += dr || dq;
        };
        go(std::integral_constant<int, 8>(), 0);
        go(std::integral_constant<int, 2>(), 1), go(std::integral_constant<int, 3>(), 1), go(std::integral_constant<int, 4>(), 1), go(std::integral_constant<int, 5>(), 1), go(std::integral_constant<int, 6>(), 1), go(std::integral_constant<int, 7>(), 1);
    }
    return bad;
}
int main(int argc, char** argv) {
    if (argc > 2 && !strcmp(argv[2], "bits")) {
        std::vector<std::vector<int>> ids(4, std::vector<int>(64));
        for (int i = 0; i < 4; ++i) for (int t = 0; t < 8; ++t) for (int k = 0; k < 8; ++k) ids[i][8 * t + k] = (k * 31 + (t % 3) * (k % 4) * 7 + i * 13) % 256;  // some shared, a token's eight all different
        const int bad = bits<T_Q4_K, T_Q5_K>("Q4_K / Q5_K", ids) + bits<T_Q5_K, T_Q6_K>("Q5_K / Q6_K", ids);
        return printf("%s\n", bad ? "FAILED" : "all ok"), bad != 0;
    }
    warm_up(2.5);
    const int nt = argc > 2 ? atoi(argv[2]) : 3, it = argc > 3 ? atoi(argv[3]) : 2000;
    g_same = argc > 4 ? atoi(argv[4]) : 0;
    std::vector<std::vector<int>> ids;
    FILE* f = fopen(argv[1], "rb");
    int hd[2];
    while (f && fread(hd, 4, 2, f) == 2) { std::vector<int> v(hd[0] * hd[1]); if (fread(v.data(), 4, v.size(), f) != v.size()) break; if (hd[0] == std::min(nt, 4) && (int)ids.size() < 2000) ids.push_back(v); }
    if (nt > 4) for (size_t i = 0; i < ids.size(); ++i) { std::vector<int> v = ids[i]; const auto& o = ids[(i + 40) % ids.size()]; for (int k = 0; k < (nt - 4) * 8; ++k) v.push_back(o[k]); static std::vector<std::vector<int>> all; all.push_back(v); if (i + 1 == ids.size()) { ids = all; break; } }  // the next four tokens of the same layer
    if (ids.empty()) return printf("no choices for %d tokens in %s\n", nt, argv[1]), 1;
#define ALL(n) run<T_Q4_K, T_Q5_K, n>("Q4_K / Q5_K", ids, it), run<T_Q4_K, T_Q6_K, n>("Q4_K / Q6_K", ids, it), run<T_Q5_K, T_Q6_K, n>("Q5_K / Q6_K", ids, it)
    if (nt == 1) ALL(1); else if (nt == 2) ALL(2); else if (nt == 3) ALL(3); else if (nt == 4) ALL(4); else if (nt == 5) ALL(5); else if (nt == 8) ALL(8);
    CK(cudaGetLastError());
}
